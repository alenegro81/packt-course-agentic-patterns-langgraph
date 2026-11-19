"""Module 2b: the extended ReAct nodes, their routing and their prompts."""

import pytest

from agentic_patterns.common.answers import GroundedAnswer
from agentic_patterns.common.tools import MODULE_2_TOOLS
from agentic_patterns.m2_react.extended.nodes import (
    answer,
    evaluate,
    execute,
    extract_thinking,
    fallback_call,
    next_after_grade,
    outcome_of,
    route,
    strategy,
)
from agentic_patterns.m2_react.extended.prompts import (
    build_grade_message,
    build_grader_prompt,
    build_strategy_message,
    format_attempts,
)
from agentic_patterns.m2_react.extended.state import CallRecord, RetrievalGrade
from tests.unit.llm_fakes import FAKE_TOOLS, FakeLLM, ai, chunk, fact

QUESTION = {"question": "What risks does Tesla see?", "tickers": ["TSLA"], "fiscal_years": [2025]}


def _record(tool="fake_search", args=None, ran=True, new=2, outcome="2 new result(s)"):
    return CallRecord(tool=tool, args=args or {"query": "x"}, ran=ran, new=new, outcome=outcome)


# --- strategy ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "thinking"),
    [
        ("<thinking>\nMISSING: x\n</thinking>\nCalling tools.", "MISSING: x"),
        ("<thinking>MISSING: cut off", "MISSING: cut off"),
        ("  plain text  ", "plain text"),
        ("", ""),
    ],
)
def test_extract_thinking(text, thinking):
    assert extract_thinking(text) == thinking


def test_strategy_plans_without_running():
    llm = FakeLLM(ai("<thinking>MISSING: risks</thinking>", ("fake_search", {"query": "cells"})))
    out = strategy(QUESTION, llm=llm, tools=FAKE_TOOLS, prompt="HINTS")
    assert out["rounds"] == 1 and out["thinking"] == "MISSING: risks" and out["next"] == "execute"
    assert [(c["name"], c["args"]) for c in out["planned"]] == [("fake_search", {"query": "cells"})]
    assert llm.bound == [t.name for t in FAKE_TOOLS]
    assert llm.prompts[0][0].content.startswith("HINTS\n\nYou plan the next tool calls")


def test_strategy_falls_back_to_a_search_before_any_knowledge():
    out = strategy({**QUESTION, "rounds": 0}, llm=FakeLLM(ai("no idea")), tools=FAKE_TOOLS,
                   prompt="")
    assert out["next"] == "execute" and out["planned"] == [fallback_call(QUESTION)]
    assert fallback_call(QUESTION)["args"] == {
        "query": QUESTION["question"], "companies": ["TSLA"], "k": 10
    }


def test_strategy_with_no_call_once_knowledge_exists_goes_to_answer():
    state = {**QUESTION, "knowledge": "Tesla depends on Panasonic [ref]."}
    out = strategy(state, llm=FakeLLM(ai("Nothing left.")), tools=FAKE_TOOLS, prompt="")
    assert out["next"] == "answer" and out["retrieval_stop"] == "no_more_calls"
    assert out["planned"] == []


def test_the_strategy_message_carries_the_history_not_the_results():
    state = {**QUESTION, "rounds": 1, "knowledge": "K", "thinking": "T", "feedback": "F",
             "attempts": [_record()], "round_results": ["RAW RESULTS"]}
    message = build_strategy_message(state)
    for part in ("Round: 2", "Knowledge so far:\nK", "previous round:\nT", "evaluator:\nF",
                 '1. fake_search({"query": "x"}) -> 2 new result(s)', "Companies: TSLA"):
        assert part in message
    assert "RAW RESULTS" not in message


# --- execute ----------------------------------------------------------------


def test_execute_runs_the_plan_through_the_guards():
    state = {
        **QUESTION,
        "planned": [
            {"name": "fake_search", "args": {"query": "x"}, "id": "1"},
            {"name": "fake_search", "args": {"query": "x"}, "id": "2"},
            {"name": "broken", "args": {"x": 1}, "id": "3"},
            {"name": "fake_figures", "args": {"company": "WMT"}, "id": "4"},
        ],
        "evidence": [chunk(1)],  # seen in an earlier round
        "attempts": [],
    }
    out = execute(state, tools=FAKE_TOOLS)
    assert out["evidence"] == [chunk(2), fact()]
    assert [r["ran"] for r in out["attempts"]] == [True, False, True, True]
    assert [r["new"] for r in out["attempts"]] == [1, 0, 0, 1]
    assert out["attempts"][1]["outcome"].startswith("Not run: the same call")
    assert out["attempts"][2]["outcome"] == "Error: RuntimeError: service down"
    assert out["attempts"][3]["outcome"] == (
        "1 new result(s) from WMT FY2025 NetIncomeLoss (XBRL); a note"
    )
    first = out["round_results"][0]
    assert first.startswith('### fake_search({"query": "x"})')
    assert "#0002" in first and "#0001" not in first
    assert "1 result(s) already seen in earlier rounds, not repeated." in first


def test_execute_skips_calls_made_in_earlier_rounds():
    state = {"planned": [{"name": "fake_search", "args": {"query": "x"}, "id": "1"}],
             "attempts": [_record()], "evidence": []}
    out = execute(state, tools=FAKE_TOOLS)
    assert out["attempts"][0]["ran"] is False and out["evidence"] == []
    failed = {**state, "attempts": [_record(ran=False, new=0, outcome="Not run: ...")]}
    assert execute(failed, tools=FAKE_TOOLS)["attempts"][0]["ran"] is True


def test_outcome_of():
    assert outcome_of([], []) == "no new results"
    assert outcome_of([], ["No values for FY2015."]) == "no new results: No values for FY2015."
    many = [chunk(i, ticker=t) for i, t in enumerate(["TSLA", "WMT", "HD", "MSFT", "NVDA"])]
    assert outcome_of(many, []).startswith("5 new result(s) from TSLA FY2025 10-K, Item 1A")
    assert outcome_of(many, []).endswith(" ...")


def test_format_attempts():
    assert format_attempts([]) == "None yet."
    assert format_attempts([_record(), _record(ran=False, outcome="Not run: x")]) == (
        '1. fake_search({"query": "x"}) -> 2 new result(s)\n'
        '2. fake_search({"query": "x"}) -> Not run: x'
    )


# --- evaluate ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("sufficient", "rounds", "expected"),
    [(True, 1, ("answer", "sufficient")), (True, 4, ("answer", "sufficient")),
     (False, 1, ("strategy", "")), (False, 4, ("answer", "round_budget"))],
)
def test_next_after_grade(sufficient, rounds, expected):
    assert next_after_grade(sufficient, rounds, max_rounds=4) == expected


def test_evaluate_replaces_the_knowledge_and_enforces_the_budget():
    grade = RetrievalGrade(knowledge="New K", feedback="Try read_section.", sufficient=False)
    state = {**QUESTION, "rounds": 4, "knowledge": "Old K", "round_results": ["R"]}
    out = evaluate(state, llm=FakeLLM(grade), system_prompt="S", max_rounds=4)
    assert out == {"knowledge": "New K", "feedback": "Try read_section.",
                   "retrieval_stop": "round_budget", "next": "answer"}
    grade = RetrievalGrade(knowledge="", feedback="ignored", sufficient=True)
    out = evaluate({**state, "rounds": 1}, llm=FakeLLM(grade), system_prompt="S", max_rounds=4)
    assert out["knowledge"] == "Old K" and out["feedback"] == "" and out["next"] == "answer"


def test_grade_schema_puts_the_decision_last():
    assert list(RetrievalGrade.model_fields)[-1] == "sufficient"


def test_the_grader_prompt_carries_the_tool_catalogue():
    with_tools = build_grader_prompt(MODULE_2_TOOLS)
    for tool in MODULE_2_TOOLS:
        assert f"- {tool.name}: " in with_tools
    without = build_grader_prompt(None)
    assert not any(tool.name in without for tool in MODULE_2_TOOLS)


def test_the_grader_sees_this_round_only():
    state = {**QUESTION, "rounds": 2, "knowledge": "K", "round_results": ["R2"],
             "attempts": [_record()]}
    message = build_grade_message(state, max_rounds=4)
    assert "Round 2 of at most 4." in message and "Results of this round:\nR2" in message


# --- answer and routing -----------------------------------------------------


def test_answer_without_evidence_needs_no_model_call():
    llm = FakeLLM()
    out = answer({"question": "q", "tickers": ["MSFT"], "fiscal_years": [2015], "evidence": []},
                 llm=llm)
    assert out["status"] == "insufficient_evidence" and out["missing"] == ["MSFT"]
    assert llm.prompts == []


def test_answer_status_is_decided_in_python():
    state = {"question": "q", "tickers": ["WMT", "HD"], "evidence": [fact("WMT")],
             "knowledge": "K", "retrieval_stop": "round_budget"}
    llm = FakeLLM(GroundedAnswer(answer="WMT spent $20.6bn [ref].", coverage="full"))
    out = answer(state, llm=llm)
    assert out["status"] == "partial" and out["missing"] == ["HD"]  # no evidence for HD
    prompt = llm.prompts[0][1].content
    assert "round budget" in prompt and "No evidence was found for: HD." in prompt


def test_route_reads_next():
    assert route({"next": "evaluate"}) == "evaluate"
