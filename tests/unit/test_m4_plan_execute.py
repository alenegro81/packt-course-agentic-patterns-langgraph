"""Module 4: v1 and v2 nodes, v2's `next_after_replan`; v3's `validate_plan`, `waves`, budget and
reserve, the sub-question loop and `execute`, extraction, the model-calling nodes, the `Send`
variant."""

import re
import threading
from functools import partial

import pytest
from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from agentic_patterns.common.analysis import QueryAnalysis
from agentic_patterns.common.answers import GroundedAnswer
from agentic_patterns.m2_react.extended.state import CallRecord
from agentic_patterns.m3_reflection.nodes import check
from agentic_patterns.m3_reflection.verdict import ReviewVerdict
from agentic_patterns.m4_plan_execute import v1_tutorial as v1
from agentic_patterns.m4_plan_execute import v2_curated as v2
from agentic_patterns.m4_plan_execute.v3_split import send
from agentic_patterns.m4_plan_execute.v3_split.budget import (
    CallCounter,
    PlanBudget,
    downstream_reserve,
)
from agentic_patterns.m4_plan_execute.v3_split.execute import (
    SubQuestionResult,
    context_for,
    execute,
    flatten,
    merge_results,
    run_sub_question,
)
from agentic_patterns.m4_plan_execute.v3_split.extract import (
    ExtractedFacts,
    KnownFact,
    LlmFact,
    extract,
    passages_to_read,
    render_knowledge,
    verify_fact,
)
from agentic_patterns.m4_plan_execute.v3_split.nodes import (
    analyse,
    answer,
    plan,
    retry_targets,
    review,
    route,
    without_facts,
)
from agentic_patterns.m4_plan_execute.v3_split.plan import (
    LlmPlan,
    LlmSubQuestion,
    QuestionPlan,
    SubQuestion,
    validate_plan,
    waves,
)
from agentic_patterns.m4_plan_execute.v3_split.state import PlanExecuteState
from tests.unit.llm_fakes import FAKE_TOOLS, FakeLLM, ai, chunk, fact

BUDGET = PlanBudget()


class FakeAgent:
    """Stands in for `create_agent`: replies with a fixed text, records the task."""

    def __init__(self, text):
        self.text, self.tasks = text, []

    def invoke(self, inputs):
        self.tasks.append(inputs["messages"][0].content)
        return {"messages": [AIMessage(self.text)]}


class BySubLLM:
    """A tool-calling model for parallel loops: replies from the script of the sub-question its
    prompt names, so the order in which threads run does not matter."""

    def __init__(self, script):
        self.script = {sid: list(replies) for sid, replies in script.items()}
        self.prompts = {}
        self._lock = threading.Lock()

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        sid = re.search(r"Sub-question \((\w+)\)", messages[1].content).group(1)
        with self._lock:
            self.prompts.setdefault(sid, messages[1].content)
            reply = self.script[sid].pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


class AlwaysCalls:
    """A model that never stops: a new search every turn. Counts its calls."""

    def __init__(self):
        self.calls = 0
        self._lock = threading.Lock()

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        with self._lock:
            self.calls += 1
            n = self.calls
        return ai("", ("fake_search", {"query": f"query {n}"}))


def sub(sid, text=None, deps=(), years=()):
    return SubQuestion(id=sid, text=text or f"question {sid}", fiscal_years=list(years),
                       depends_on=list(deps))


def qplan(*subs, mode="multi_part"):
    return QuestionPlan(mode=mode, rationale="r", sub_questions=list(subs))


def raw_plan(*subs):
    return LlmPlan(rationale="r", mode="multi_part", sub_questions=[
        LlmSubQuestion(id=sid, text=text, depends_on=list(deps)) for sid, text, deps in subs
    ])


# --- v1 ---------------------------------------------------------------------


def test_v1_nodes():
    llm = FakeLLM(v1.Plan(steps=["get WMT net income", "compare"]))
    out = v1.plan_step({"question": "Q?"}, llm=llm, tools=FAKE_TOOLS)
    assert out == {"plan": ["get WMT net income", "compare"]}
    assert "- fake_search: Fake search" in llm.prompts[0][0].content

    agent = FakeAgent("$19,436M [WMT FY2025 NetIncomeLoss]")
    out = v1.execute_step({"plan": ["get WMT net income", "compare"]}, agent=agent)
    assert out == {"past_steps": [("get WMT net income", "$19,436M [WMT FY2025 NetIncomeLoss]")]}
    assert "executing step 1: get WMT net income" in agent.tasks[0]

    state = {"question": "Q?", "plan": ["compare"], "past_steps": out["past_steps"]}
    assert v1.replan_step(state, llm=FakeLLM(v1.Act(action=v1.Response(response="A")))) == {
        "response": "A"}
    assert v1.replan_step(state, llm=FakeLLM(v1.Act(action=v1.Plan(steps=["x"])))) == {
        "plan": ["x"]}
    assert v1.should_end({"response": "A"}) == END
    assert v1.should_end({"response": ""}) == "execute_step"


# --- v2 ---------------------------------------------------------------------

STEP = v2.PlanStep(action="a", description="d", reason="r")


@pytest.mark.parametrize(
    ("act", "steps_run", "replans", "move", "why"),
    [
        ({"response": "A"}, 1, 0, "end", "answered"),
        ({"response": "A", "steps": [STEP]}, 1, 0, "end",
         "answered (the model set response and steps: response taken)"),
        ({"replan_feedback": "wrong tool"}, 1, 0, "plan", "full replan"),
        ({"replan_feedback": "wrong tool"}, 1, 1, "stop", "replan budget spent (1 replan(s))"),
        ({"replan_feedback": "wrong", "steps": [STEP]}, 1, 1, "execute",
         ("continue: 1 step(s) left (the model set replan_feedback and steps: "
         "replan_feedback taken)")),
        ({"steps": [STEP]}, 2, 0, "execute", "continue: 1 step(s) left"),
        ({"steps": [STEP]}, 6, 0, "stop", "step budget spent (6 steps)"),
        ({"steps": []}, 1, 0, "stop", "the replanner chose no move"),
        ({}, 1, 0, "stop", "the replanner chose no move"),
    ],
)
def test_next_after_replan(act, steps_run, replans, move, why):
    decided = v2.next_after_replan(v2.Act(knowledge="k", **act), steps_run=steps_run,
                                   max_steps=6, replans=replans, max_replans=1)
    assert decided == (move, why)


def test_v2_plan_step_replans_and_never_returns_an_empty_plan():
    llm = FakeLLM(v2.Plan(steps=[]))
    state = {"question": "Q?", "knowledge": "k", "replan_feedback": "wrong year", "replans": 0}
    out = v2.plan_step(state, llm=llm, system_prompt="sys")
    assert out["replans"] == 1 and out["replan_feedback"] == ""
    assert [s.description for s in out["plan"]] == ["Q?"]
    assert "Why the previous plan failed:\nwrong year" in llm.prompts[0][2].content


def test_v2_execute_and_replan_steps():
    agent = FakeAgent("found it")
    out = v2.execute_step({"plan": [STEP], "knowledge": "k1", "steps_run": 1}, agent=agent)
    assert out == {"past_steps": [("a", "found it")], "steps_run": 2}
    assert "Accumulated knowledge:\nk1" in agent.tasks[0]

    state = {"question": "Q?", "plan": [STEP], "past_steps": out["past_steps"],
             "knowledge": "k1", "steps_run": 6}
    stop = v2.replan_step(state, llm=FakeLLM(v2.Act(knowledge="k2", steps=[STEP])))
    assert stop["next"] == END and stop["knowledge"] == "k2"
    assert stop["response"].startswith("Stopped: step budget spent (6 steps).")
    assert stop["response"].endswith("k2")
    go = v2.replan_step({**state, "steps_run": 1}, llm=FakeLLM(v2.Act(knowledge="k2",
                                                                       steps=[STEP])))
    assert go["next"] == "execute_step" and go["plan"] == [STEP]
    replan = v2.replan_step(state, llm=FakeLLM(v2.Act(knowledge="", replan_feedback="no")))
    assert replan["next"] == "plan_step" and replan["knowledge"] == "k1"


# --- v3: validate_plan and waves -------------------------------------------


def test_a_clean_plan_needs_no_correction():
    raw = raw_plan(("s1", "WMT net income FY2023-2025", ()), ("s2", "why", ("s1",)))
    corrected, notes = validate_plan(raw, "Q?", max_sub_questions=6)
    assert notes == [] and corrected.mode == "multi_part"
    assert [(s.id, s.depends_on) for s in corrected.sub_questions] == [("s1", []), ("s2", ["s1"])]


def test_validate_plan_renames_and_drops():
    raw = raw_plan(("s1", "a", ()), ("s1", "b", ()), ("", "c", ()), ("s4", "  ", ()))
    corrected, notes = validate_plan(raw, "Q?", max_sub_questions=6)
    assert [s.id for s in corrected.sub_questions] == ["s1", "s5", "s6"]
    assert notes == ["renamed duplicate id 's1' to s5", "renamed a missing id '' to s6",
                     "dropped s4: no text"]


def test_validate_plan_truncates_then_drops_dangling_dependencies():
    raw = raw_plan(("s1", "a", ()), ("s2", "b", ("s3", "s2")), ("s3", "c", ()))
    corrected, notes = validate_plan(raw, "Q?", max_sub_questions=2)
    assert [(s.id, s.depends_on) for s in corrected.sub_questions] == [("s1", []), ("s2", [])]
    assert notes == ["truncated 3 sub-questions to 2",
                     "dropped dependencies ['s3', 's2'] of s2: no such sub-question"]


def test_validate_plan_drops_every_dependency_on_a_cycle():
    raw = raw_plan(("s1", "a", ("s2",)), ("s2", "b", ("s1",)), ("s3", "c", ("s1",)))
    corrected, notes = validate_plan(raw, "Q?", max_sub_questions=6)
    assert all(s.depends_on == [] for s in corrected.sub_questions)
    assert notes == ["dependency cycle: every dependency dropped"]


@pytest.mark.parametrize("raw", [None, raw_plan(), raw_plan(("s1", " ", ()))])
def test_no_usable_plan_becomes_the_whole_question(raw):
    corrected, notes = validate_plan(raw, "Q?", max_sub_questions=6)
    assert corrected.mode == "point_lookup"
    assert [(s.id, s.text) for s in corrected.sub_questions] == [("s1", "Q?")]
    assert notes[-1] == "no usable sub-question: the whole question is one sub-question"


def ids(found):
    return [[s.id for s in wave] for wave in found]


def test_waves():
    assert ids(waves([sub("s1"), sub("s2"), sub("s3")])) == [["s1", "s2", "s3"]]
    assert ids(waves([sub("s3", deps=["s2"]), sub("s2", deps=["s1"]), sub("s1")])) == [
        ["s1"], ["s2"], ["s3"]]
    diamond = [sub("s1"), sub("s2", deps=["s1"]), sub("s3", deps=["s1"]),
               sub("s4", deps=["s2", "s3"])]
    assert ids(waves(diamond)) == [["s1"], ["s2", "s3"], ["s4"]]
    # a retry re-runs a subset: a dependency outside it counts as done
    assert ids(waves([sub("s4", deps=["s2"])])) == [["s4"]]
    # a cycle cannot loop forever
    assert ids(waves([sub("s1", deps=["s2"]), sub("s2", deps=["s1"])])) == [["s1", "s2"]]


# --- v3: budget --------------------------------------------------------------


def test_call_counter_keeps_the_reserve():
    counter = CallCounter(5)
    assert [counter.spend(reserve=3) for _ in range(3)] == [True, True, False]
    assert counter.used == 2 and counter.remaining == 3
    assert [counter.spend() for _ in range(4)] == [True, True, True, False]


def test_call_counter_is_safe_across_threads():
    counter = CallCounter(10)
    granted = []
    threads = [threading.Thread(target=lambda: granted.append(counter.spend()))
               for _ in range(50)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert counter.used == 10 and granted.count(True) == 10


def test_downstream_reserve():
    assert downstream_reserve(3, 1) == 6  # 3 extractions, answer, 1 retry, review
    assert downstream_reserve(0, 0) == 2


# --- v3: the sub-question loop -----------------------------------------------


def test_run_sub_question_until_done():
    llm = FakeLLM(ai("", ("fake_figures", {"company": "WMT"}),
                     ("fake_figures", {"company": "WMT"})),
                  ai("WMT earned $19,436M [WMT FY2025 NetIncomeLoss]."))
    counter = CallCounter(10)
    out = run_sub_question(sub("s1"), llm=llm, tools=FAKE_TOOLS, counter=counter, reserve=0,
                           budget=BUDGET, context="extra")
    assert (out.stopped_because, out.rounds, counter.used) == ("done", 2, 2)
    assert out.summary == "WMT earned $19,436M [WMT FY2025 NetIncomeLoss]."
    assert [item.ref for item in out.evidence] == ["WMT FY2025 NetIncomeLoss"]
    assert [(c["ran"], c["new"]) for c in out.calls] == [(True, 1), (False, 0)]
    assert out.calls[1]["outcome"].startswith("Not run: the same call")
    assert llm.prompts[0][1].content.endswith("Fiscal years: not specified\n\nextra")


def test_run_sub_question_stops_at_each_budget():
    refused = run_sub_question(sub("s1"), llm=AlwaysCalls(), tools=FAKE_TOOLS,
                               counter=CallCounter(4), reserve=4, budget=BUDGET)
    assert (refused.stopped_because, refused.rounds) == ("llm_budget", 0)

    endless = AlwaysCalls()
    rounds = run_sub_question(sub("s1"), llm=endless, tools=FAKE_TOOLS, counter=CallCounter(99),
                              reserve=0, budget=BUDGET)
    assert (rounds.stopped_because, rounds.rounds, endless.calls) == ("round_budget", 3, 3)
    assert [c["new"] for c in rounds.calls] == [2, 0, 0]  # the same two chunks every time


def test_run_sub_question_survives_a_model_error():
    llm = FakeLLM(RuntimeError("provider down"))
    out = run_sub_question(sub("s1"), llm=llm, tools=FAKE_TOOLS, counter=CallCounter(5),
                           reserve=0, budget=BUDGET)
    assert out.stopped_because == "error"
    assert out.summary == "Model error: RuntimeError: provider down"


def test_context_for_shows_dependencies_prior_evidence_and_feedback():
    results = {
        "s1": SubQuestionResult("s1", evidence=[fact(fy=2023, value=11_680e6), chunk(1)],
                                summary="FY2023 was lowest"),
        "s2": SubQuestionResult("s2", evidence=[chunk(7)]),
    }
    text = context_for(sub("s2", deps=["s1", "s9"]), results, "read Item 7")
    assert "What s1, which this sub-question depends on, found:\nFY2023 was lowest\n" in text
    assert "[WMT FY2023 NetIncomeLoss] Net income: $11,680M" in text
    assert "passage 1" not in text  # dependencies' passages are not passed on
    assert "Already found for this sub-question (do not fetch it again): " \
           "TSLA FY2025 10-K Item 1A #0007" in text
    assert text.endswith("A reviewer asked for: read Item 7")
    assert context_for(sub("s1"), {}) == ""


def test_merge_and_flatten():
    call = CallRecord(tool="t", args={}, ran=True, new=1, outcome="o")
    prior = SubQuestionResult("s1", [chunk(1)], [call], "old", 2, "round_budget")
    new = SubQuestionResult("s1", [chunk(1), chunk(2)], [call], "", 1, "done")
    merged = merge_results(prior, new)
    assert [c.sequence for c in merged.evidence] == [1, 2]
    assert (len(merged.calls), merged.summary, merged.rounds, merged.stopped_because) == (
        2, "old", 3, "done")
    assert merge_results(None, new) is new
    evidence, attempts = flatten(qplan(sub("s1"), sub("s2")),
                                 {"s1": merged, "s2": SubQuestionResult("s2", [chunk(2)])})
    assert [c.sequence for c in evidence] == [1, 2] and len(attempts) == 2


# --- v3: execute ---------------------------------------------------------------


def test_execute_runs_waves_and_a_dependent_sees_its_dependencies():
    llm = BySubLLM({
        "s1": [ai("", ("fake_figures", {"company": "WMT"})), ai("WMT FY2025 $19,436M")],
        "s2": [ai("", ("fake_search", {"query": "risks"})), ai("two passages")],
        "s3": [ai("nothing more to fetch")],
    })
    state = {"plan": qplan(sub("s1"), sub("s2"), sub("s3", deps=["s1"])),
             "pending": ["s1", "s2", "s3"], "feedback": ""}
    out = execute(state, llm=llm, tools=FAKE_TOOLS, counter=CallCounter(20), budget=BUDGET)
    assert out["fresh"] == ["s1", "s2", "s3"] and out["pending"] == [] and out["next"] == "extract"
    assert {sid: r.stopped_because for sid, r in out["results"].items()} == {
        "s1": "done", "s2": "done", "s3": "done"}
    assert "WMT FY2025 $19,436M" in llm.prompts["s3"]  # ran after s1, and saw it
    assert [item.ref for item in out["evidence"]] == [
        "WMT FY2025 NetIncomeLoss", "TSLA FY2025 10-K Item 1A #0001",
        "TSLA FY2025 10-K Item 1A #0002"]
    assert len(out["attempts"]) == 2


def test_execute_keeps_the_reserve_for_the_stages_after_it():
    """Three loops that never stop, 12 calls in all: without a reserve they spend everything;
    with it they leave the extractions, the answer, its retry and the review."""
    state = {"plan": qplan(sub("s1"), sub("s2"), sub("s3")), "pending": ["s1", "s2", "s3"]}
    counter = CallCounter(12)
    out = execute(state, llm=AlwaysCalls(), tools=FAKE_TOOLS, counter=counter, budget=BUDGET)
    assert counter.used == 12 - downstream_reserve(3, 1) == 6
    # which loop gets refused depends on the threads; at least one is
    assert "llm_budget" in {r.stopped_because for r in out["results"].values()}

    greedy = CallCounter(12)
    for sid in ("s1", "s2", "s3"):
        run_sub_question(sub(sid), llm=AlwaysCalls(), tools=FAKE_TOOLS, counter=greedy,
                         reserve=0, budget=PlanBudget(max_rounds_per_sub_question=10))
    assert greedy.used == 12 and not greedy.spend()  # nothing left for the answer


# --- v3: extract ---------------------------------------------------------------

PASSAGE = chunk(103, "WMT", 2023, "7",
                "Operating income included charges of $3.3 billion related to opioid-related "
                "legal settlements.")
FACT_OK = LlmFact(statement="Walmart's FY2023 operating income included $3.3 billion of opioid "
                  "settlement charges.", refs=["WMT FY2023 10-K Item 7 #0103"])


@pytest.mark.parametrize(
    ("statement", "refs", "why"),
    [
        (FACT_OK.statement, FACT_OK.refs, ""),
        (FACT_OK.statement, ["nope", "WMT FY2023 10-K Item 7 #0103"], ""),
        ("Charges were $3.25 billion.", FACT_OK.refs,
         "figures not stated in the cited evidence: 3.25 billion"),
        ("The charges were $3.3 billion.", ["WMT FY2023 10-K Item 7 #0999"],
         "cites no evidence of this sub-question"),
        ("  ", FACT_OK.refs, "empty statement"),
    ],
)
def test_verify_fact(statement, refs, why):
    found, reason = verify_fact(LlmFact(statement=statement, refs=refs), [PASSAGE])
    assert reason == why
    assert found == ([] if why else ["WMT FY2023 10-K Item 7 #0103"])


def test_verify_fact_accepts_no_arithmetic():
    facts = [fact(fy=2023, value=11_680e6), fact(fy=2025, value=19_436e6)]
    ok = LlmFact(statement="Net income was $11,680M.", refs=["WMT FY2023 NetIncomeLoss"])
    derived = LlmFact(statement="Net income rose by $7,756M.",
                      refs=["WMT FY2023 NetIncomeLoss", "WMT FY2025 NetIncomeLoss"])
    assert verify_fact(ok, facts)[1] == ""
    assert verify_fact(derived, facts)[1] == "figures not stated in the cited evidence: 7,756M"


def test_passages_to_read_puts_the_cited_ones_first():
    chunks = [chunk(i) for i in range(1, 6)]
    chosen = passages_to_read(chunks, "see [TSLA FY2025 10-K Item 1A #0004]", limit=3)
    assert [c.sequence for c in chosen] == [4, 1, 2]


def test_extract_needs_no_call_for_figures_and_verifies_passages():
    results = {
        "s1": SubQuestionResult("s1", [fact(fy=2023, value=11_680e6)]),
        "s2": SubQuestionResult("s2", [PASSAGE]),
        "s3": SubQuestionResult("s3", []),
    }
    plan_ = qplan(sub("s1"), sub("s2"), sub("s3"))
    llm = FakeLLM(ExtractedFacts(facts=[
        FACT_OK, LlmFact(statement="Charges were $4 billion.", refs=FACT_OK.refs)]))
    counter = CallCounter(5)
    out = extract({"plan": plan_, "fresh": ["s1", "s2", "s3"], "results": results},
                  llm=llm, counter=counter)
    assert counter.used == 1 and len(llm.prompts) == 1  # s2 only
    assert [(f.id, f.refs) for f in out["facts"]] == [
        ("s1.f1", ["WMT FY2023 NetIncomeLoss"]), ("s2.f1", ["WMT FY2023 10-K Item 7 #0103"])]
    assert out["facts"][0].statement == "WMT FY2023 Net income: $11,680M (period ended 2023-01-31)"
    assert out["dropped"] == [{"sub_question": "s2", "statement": "Charges were $4 billion.",
                               "why": "figures not stated in the cited evidence: 4 billion"}]
    assert "s3: question s3\n- no verified facts" in out["knowledge"]
    assert ("- s1.f1: WMT FY2023 Net income: $11,680M (period ended 2023-01-31) "
            "[WMT FY2023 NetIncomeLoss]") in out["knowledge"]


def test_extract_on_a_retry_keeps_the_other_facts_and_logs_refusals():
    plan_ = qplan(sub("s1"), sub("s2"))
    kept = KnownFact(id="s1.f1", sub_question_id="s1", statement="x", refs=["r"])
    old = KnownFact(id="s2.f1", sub_question_id="s2", statement="y", refs=["r"])
    state = {"plan": plan_, "fresh": ["s2"], "facts": [kept, old],
             "results": {"s2": SubQuestionResult("s2", [PASSAGE])}}
    out = extract(state, llm=FakeLLM(), counter=CallCounter(0))
    assert out["facts"] == [kept]
    assert out["review_log"] == ["extract s2: call budget spent, its passages were not read"]
    failed = extract(state, llm=FakeLLM(RuntimeError("x")), counter=CallCounter(1))
    assert failed["review_log"] == ["extract s2: the call failed (RuntimeError)"]


def test_render_knowledge():
    facts = [KnownFact(id="s1.f1", sub_question_id="s1", statement="A.", refs=["r1", "r2"])]
    assert render_knowledge(qplan(sub("s1", "first"), sub("s2", "second")), facts) == (
        "s1: first\n- s1.f1: A. [r1; r2]\n\ns2: second\n- no verified facts")


# --- v3: plan, answer, review ----------------------------------------------------


def test_plan_node():
    llm = FakeLLM(raw_plan(("s1", "a", ()), ("s1", "b", ())))
    out = plan({"question": "Q?", "tickers": ["WMT"], "fiscal_years": [2023]}, llm=llm,
               system_prompt="sys", counter=CallCounter(10), budget=BUDGET)
    assert out["pending"] == ["s1", "s3"] and out["next"] == "execute"
    assert out["plan_notes"] == ["renamed duplicate id 's1' to s3"]
    assert llm.prompts[0][1].content == "Question: Q?\n\nCompanies: WMT. Fiscal years: FY2023."

    refused = plan({"question": "Q?"}, llm=FakeLLM(), system_prompt="sys",
                   counter=CallCounter(3), budget=BUDGET)  # reserve: answer, retry, review
    assert refused["plan_notes"][0] == "call budget spent before planning"
    assert [s.text for s in refused["plan"].sub_questions] == ["Q?"]


FACTS = [KnownFact(id="s1.f1", sub_question_id="s1", statement="x", refs=["r"])]


def test_answer_node():
    plan_ = qplan(sub("s1"), sub("s2"))
    assert without_facts(plan_, FACTS) == ["s2: question s2"]
    none = answer({"question": "Q?", "plan": plan_, "facts": []}, llm=FakeLLM(),
                  counter=CallCounter(5))
    assert none["status"] == "insufficient_evidence"
    llm = FakeLLM(GroundedAnswer(answer="A [r]", coverage="full"))
    out = answer({"question": "Q?", "plan": plan_, "facts": FACTS, "knowledge": "k"}, llm=llm,
                 counter=CallCounter(5))
    assert out == {"answer": "A [r]", "status": "partial", "missing": ["s2: question s2"]}
    assert "No evidence was found for: s2: question s2." in llm.prompts[0][1].content
    refused = answer({"question": "Q?", "plan": plan_, "facts": FACTS}, llm=FakeLLM(),
                     counter=CallCounter(0))
    assert refused["status"] == "insufficient_evidence"
    assert refused["review_log"] == ["answer: call budget spent"]


def test_retry_targets():
    plan_ = qplan(sub("s1"), sub("s2"))
    assert retry_targets(plan_, FACTS) == ["s2"]
    assert retry_targets(plan_, FACTS + [KnownFact(id="s2.f1", sub_question_id="s2",
                                                   statement="y", refs=["r"])]) == ["s1", "s2"]


def review_state(**extra):
    return {"question": "Q?", "plan": qplan(sub("s1"), sub("s2")), "facts": FACTS,
            "status": "partial", "missing": ["s2: question s2"], "answer": "A [r]",
            "knowledge": "k", "attempts": [], **extra}


def test_review_retries_only_the_sub_questions_without_facts():
    verdict = ReviewVerdict(feedback="get_figures for s2", missing=["s2"],
                            action="retry_retrieval")
    out = review(review_state(), llm=FakeLLM(verdict), system_prompt="sys",
                 counter=CallCounter(5))
    assert (out["next"], out["pending"], out["retrieval_retries"]) == ("execute", ["s2"], 1)
    assert out["feedback"] == "get_figures for s2"


def test_review_ends_when_accepted_or_refused():
    accept = ReviewVerdict(feedback="", covered=["s1"], missing=["s2"], action="accept_partial")
    out = review(review_state(), llm=FakeLLM(accept), system_prompt="sys",
                 counter=CallCounter(5))
    assert (out["next"], out["status"], out["missing"]) == ("end", "partial", ["s2"])
    refused = review(review_state(), llm=FakeLLM(), system_prompt="sys", counter=CallCounter(0))
    assert refused == {"next": "end",
                       "review_log": ["review: call budget spent -> the draft stands"]}


def test_module_3_check_runs_on_the_v3_state():
    evidence = [fact(fy=2023, value=11_680e6)]
    state = {"question": "Q?", "status": "answered", "evidence": evidence,
             "answer": "Lowest in FY2023: $11,680M [WMT FY2023 NetIncomeLoss]."}
    assert check(state)["next"] == "review"
    bad = check({**state, "answer": "$11,800M [WMT FY2023 NetIncomeLoss]"})
    assert bad["next"] == "answer" and "11,800M" in bad["answer_feedback"]


# --- v3: the Send variant ----------------------------------------------------------


def test_ready_and_dispatch():
    plan_ = qplan(sub("s1"), sub("s2"), sub("s3", deps=["s1"]))
    assert [s.id for s in send.ready(plan_, ["s1", "s2", "s3"])] == ["s1", "s2"]
    assert [s.id for s in send.ready(plan_, ["s3"])] == ["s3"]
    sends = send.dispatch({"plan": plan_, "pending": ["s3"],
                           "results": {"s1": SubQuestionResult("s1", summary="found")}},
                          budget=BUDGET)
    assert len(sends) == 1 and isinstance(sends[0], Send) and sends[0].node == "run_sub_question"
    assert sends[0].arg["reserve"] == downstream_reserve(3, 1)
    assert "found" in sends[0].arg["context"]
    assert send.dispatch({"plan": plan_, "pending": []}, budget=BUDGET) == "done"


def test_send_graph_runs_the_waves():
    llm = BySubLLM({"s1": [ai("one")], "s2": [ai("two")], "s3": [ai("three")]})
    graph = StateGraph(send.SendState)
    graph.add_node("run_sub_question", partial(send.run_one, llm=llm, tools=FAKE_TOOLS,
                                               counter=CallCounter(20), budget=BUDGET))
    graph.add_node("collect", send.collect)
    route = partial(send.dispatch, budget=BUDGET)
    paths = {"run_sub_question": "run_sub_question", "done": END}
    graph.add_conditional_edges(START, route, paths)
    graph.add_edge("run_sub_question", "collect")
    graph.add_conditional_edges("collect", route, paths)
    app = graph.compile()
    plan_ = qplan(sub("s1"), sub("s2"), sub("s3", deps=["s1"]))
    out = app.invoke({"plan": plan_, "pending": ["s1", "s2", "s3"], "results": {}})
    assert out["waves"] == [["s1", "s2"], ["s3"]]
    assert {sid: r.summary for sid, r in out["results"].items()} == {
        "s1": "one", "s2": "two", "s3": "three"}
    assert "one" in llm.prompts["s3"]


def test_analyse_is_charged_to_the_counter():
    reply = QueryAnalysis(reasoning="r", companies=["Walmart"], fiscal_years=[2023], metrics=[],
                          search_query="q", in_annual_report=True)
    counter = CallCounter(5)
    out = analyse({"question": "Q?"}, llm=FakeLLM(reply), counter=counter)
    assert out["next"] == "retrieve" and out["tickers"] == ["WMT"] and counter.used == 1


def test_route_compiles_with_the_v3_state():
    """Module 2's `route` is hinted `ExtendedState`; LangGraph would add its channels and clash
    on `attempts`. v3's own router is untyped."""
    graph = StateGraph(PlanExecuteState)
    graph.add_node("check", lambda s: {"next": "end"})
    graph.add_edge(START, "check")
    graph.add_conditional_edges("check", route, {"end": END})
    assert graph.compile().invoke({"question": "Q?"})["next"] == "end"
