"""Module 4: v1's checker and `next_after_check`; v2's `open_moves`, `next_after_replan` and nodes;
v3's scope rule, `validate_plan`, `final_status`, `next_after_join`, the nodes, and the graph
with `Send` over a fake sub-agent."""

import threading
from functools import partial

import pytest
from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from agentic_patterns.m4_plan_execute import v1_fixed_plan as v1
from agentic_patterns.m4_plan_execute import v2_curated as v2
from agentic_patterns.m4_plan_execute import v3_subquestions as v3
from tests.unit.llm_fakes import FAKE_TOOLS, FakeLLM


class FakeAgent:
    """Stands in for `create_agent`: replies with a fixed text, records the task."""

    def __init__(self, text):
        self.text, self.tasks = text, []

    def invoke(self, inputs):
        self.tasks.append(inputs["messages"][0].content)
        return {"messages": [AIMessage(self.text)]}


# --- v1 ---------------------------------------------------------------------


def test_v1_plan_step_never_returns_an_empty_plan():
    llm = FakeLLM(v1.Plan(steps=["get WMT net income", "compare"]), v1.Plan(steps=[]))
    out = v1.plan_step({"question": "Q?"}, llm=llm, tools=FAKE_TOOLS)
    assert out == {"plan": ["get WMT net income", "compare"], "cursor": 0}
    assert "- fake_search: Fake search" in llm.prompts[0][0].content
    assert v1.plan_step({"question": "Q?"}, llm=llm, tools=FAKE_TOOLS)["plan"] == ["Q?"]


def test_v1_execute_step_runs_the_step_at_the_cursor_with_the_results_so_far():
    agent = FakeAgent("FY2023 is lowest [WMT FY2023 NetIncomeLoss]")
    plan = ["get WMT net income", "read the 10-K of that year"]
    first = v1.execute_step({"plan": plan, "cursor": 0}, agent=agent)
    assert first == {"past_steps": [(plan[0], agent.text)], "cursor": 1}
    assert "executing step 1: get WMT net income" in agent.tasks[0]
    assert "What the steps before it found" not in agent.tasks[0]

    v1.execute_step({"plan": plan, "cursor": 1, **first}, agent=agent)
    assert "executing step 2: read the 10-K of that year" in agent.tasks[1]
    assert f"Result: {agent.text}" in agent.tasks[1]


@pytest.mark.parametrize(
    ("decision", "answer", "cursor", "move", "why"),
    [
        ("answer", "A", 1, "end", "answered"),
        ("answer", None, 1, "end", "answer chosen, none written"),
        ("continue", None, 1, "execute", "continue with step 2 of 2"),
        ("continue", None, 2, "end", "every step has run and the checker did not answer"),
    ],
)
def test_next_after_check(decision, answer, cursor, move, why):
    check = v1.Check(reasoning="r", answer=answer, decision=decision)
    assert v1.next_after_check(check, cursor=cursor, n_steps=2) == (move, why)


def test_v1_check_step():
    state = {"question": "Q?", "plan": ["a", "b"], "cursor": 1, "past_steps": [("a", "found x")]}
    llm = FakeLLM(v1.Check(reasoning="r", decision="continue"))
    out = v1.check_step(state, llm=llm)
    assert out == {"check_log": ["execute: continue with step 2 of 2"], "next": "execute_step"}
    assert "Next step: b" in llm.prompts[0][1].content

    done = {**state, "cursor": 2}
    llm = FakeLLM(v1.Check(reasoning="r", decision="continue"))
    out = v1.check_step(done, llm=llm)
    assert "you must choose `answer`" in llm.prompts[0][1].content
    assert out["next"] == END and out["response"].startswith("No answer (every step has run")
    assert "Result: found x" in out["response"]

    out = v1.check_step(done, llm=FakeLLM(v1.Check(reasoning="r", answer="A", decision="answer")))
    assert out["response"] == "A" and out["next"] == END


def test_v1_graph_runs_the_plan_until_the_checker_answers():
    llm = FakeLLM(v1.Plan(steps=["a", "b", "c"]),
                  v1.Check(reasoning="r", decision="continue"),
                  v1.Check(reasoning="r", answer="A", decision="answer"))
    agent = FakeAgent("found")
    graph = StateGraph(v1.PlanExecute)
    graph.add_node("plan_step", partial(v1.plan_step, llm=llm, tools=FAKE_TOOLS))
    graph.add_node("execute_step", partial(v1.execute_step, agent=agent))
    graph.add_node("check_step", partial(v1.check_step, llm=llm))
    graph.add_edge(START, "plan_step")
    graph.add_edge("plan_step", "execute_step")
    graph.add_edge("execute_step", "check_step")
    graph.add_conditional_edges("check_step", v1.route, ["execute_step", END])
    out = graph.compile().invoke({"question": "Q?"})
    assert out["response"] == "A" and out["cursor"] == 2 and len(agent.tasks) == 2
    assert out["check_log"] == ["execute: continue with step 2 of 3", "end: answered"]


# --- v2 ---------------------------------------------------------------------

STEP = v2.PlanStep(action="a", description="d", reason="r")
STEP2 = v2.PlanStep(action="b", description="d2", reason="r2")


@pytest.mark.parametrize(
    ("steps_left", "steps_run", "replans", "moves"),
    [
        (1, 1, 0, ["answer", "continue", "replan"]),
        (0, 1, 0, ["answer", "replan"]),
        (1, 6, 0, ["answer", "replan"]),
        (1, 1, 1, ["answer", "continue"]),
        (0, 6, 1, ["answer"]),
    ],
)
def test_open_moves(steps_left, steps_run, replans, moves):
    assert v2.open_moves(steps_left=steps_left, steps_run=steps_run, max_steps=6,
                         replans=replans, max_replans=1) == moves


@pytest.mark.parametrize(
    ("act", "steps_left", "steps_run", "replans", "move", "why"),
    [
        ({"decision": "answer", "answer": "A"}, 1, 1, 0, "end", "answered"),
        ({"decision": "answer"}, 1, 1, 0, "stop", "answer chosen, none written"),
        ({"decision": "replan", "feedback": "wrong tool"}, 1, 1, 0, "plan", "replan"),
        ({"decision": "replan"}, 1, 1, 1, "execute",
         "replan budget spent (1): continue with the plan"),
        ({"decision": "replan"}, 0, 1, 1, "stop", "replan budget spent (1 replan(s))"),
        ({"decision": "continue"}, 2, 2, 0, "execute", "continue: 2 step(s) left"),
        ({"decision": "continue"}, 1, 6, 0, "stop", "step budget spent (6 steps)"),
        ({"decision": "continue"}, 0, 2, 0, "stop",
         "every step has run and the replanner did not answer"),
    ],
)
def test_next_after_replan(act, steps_left, steps_run, replans, move, why):
    decided = v2.next_after_replan(v2.Act(knowledge="k", **act), steps_left=steps_left,
                                   steps_run=steps_run, max_steps=6, replans=replans,
                                   max_replans=1)
    assert decided == (move, why)


def test_v2_plan_step_replans_and_never_returns_an_empty_plan():
    llm = FakeLLM(v2.Plan(steps=[]))
    state = {"question": "Q?", "knowledge": "k", "replan_feedback": "wrong year", "replans": 0}
    out = v2.plan_step(state, llm=llm, system_prompt="sys")
    assert out["replans"] == 1 and out["replan_feedback"] == "" and out["cursor"] == 0
    assert [s.description for s in out["plan"]] == ["Q?"]
    assert "Why the previous plan failed:\nwrong year" in llm.prompts[0][2].content


def test_v2_execute_step_runs_the_step_at_the_cursor():
    agent = FakeAgent("found it")
    out = v2.execute_step({"plan": [STEP, STEP2], "cursor": 1, "knowledge": "k1",
                           "steps_run": 1}, agent=agent)
    assert out == {"past_steps": [("b", "found it")], "cursor": 2, "steps_run": 2}
    assert "Execute step 2 only" in agent.tasks[0] and "What to do: d2" in agent.tasks[0]
    assert "Accumulated knowledge:\nk1" in agent.tasks[0]


def test_v2_replan_step():
    state = {"question": "Q?", "plan": [STEP, STEP2], "cursor": 1, "knowledge": "k1",
             "past_steps": [("a", "found it")], "steps_run": 1, "replans": 0}
    llm = FakeLLM(v2.Act(knowledge="k2", decision="continue"))
    go = v2.replan_step(state, llm=llm)
    assert go == {"knowledge": "k2", "replan_log": ["continue -> execute: continue: 1 step(s) left"],
                  "next": "execute_step"}  # the plan is not rewritten
    assert "Moves open now: `answer`, `continue` (next step: [b] d2), `replan`." in (
        llm.prompts[0][1].content)

    stop = v2.replan_step({**state, "steps_run": 6, "replans": 1},
                          llm=FakeLLM(v2.Act(knowledge="k2", decision="continue")))
    assert stop["next"] == END and stop["response"].startswith(
        "Stopped: step budget spent (6 steps).")
    assert stop["response"].endswith("k2")

    replan = v2.replan_step(state, llm=FakeLLM(v2.Act(knowledge="", feedback="no",
                                                      decision="replan")))
    assert replan["next"] == "plan_step" and replan["knowledge"] == "k1"
    assert replan["replan_feedback"] == "no"

    answer = v2.replan_step(state, llm=FakeLLM(v2.Act(knowledge="k2", answer="A",
                                                      decision="answer")))
    assert answer["response"] == "A" and answer["next"] == END


# --- v3: plan ---------------------------------------------------------------


def llm_plan(*subs, companies=("Walmart",), in_annual_report=True):
    return v3.LlmPlan(reasoning="r", companies=list(companies), in_annual_report=in_annual_report,
                      sub_questions=list(subs))


@pytest.mark.parametrize(
    ("companies", "in_annual_report", "problem"),
    [
        (["Walmart", "Home Depot"], True, ""),
        (["Walmart", "Apple"], True, "names a company the course does not cover: Apple"),
        ([], True, "names no company"),
        (["Walmart"], False, "not about what an annual report says"),
    ],
)
def test_scope_problem(companies, in_annual_report, problem):
    raw = llm_plan(companies=companies, in_annual_report=in_annual_report)
    assert v3.scope_problem(raw) == problem


def test_validate_plan_declines_out_of_scope_in_round_1_only():
    raw = llm_plan("Apple's revenue in fiscal 2025", companies=["Apple"])
    declined = v3.validate_plan(raw, "Q?", asked=[], round=1)
    assert declined.declined.startswith("names a company") and declined.sub_questions == []
    later = v3.validate_plan(raw, "Q?", asked=["s1 text"], round=2)
    assert later.declined == "" and [s["id"] for s in later.sub_questions] == ["s2"]


def test_validate_plan_cleans_numbers_and_caps():
    raw = llm_plan(" WMT net income FY2023-2025 ", "", "wmt NET income fy2023-2025",
                   "HD net income", "TSLA", "MSFT", "NVDA")
    checked = v3.validate_plan(raw, "Q?", asked=["HD net income"], round=1, max_sub_questions=3)
    assert [s["question"] for s in checked.sub_questions] == [
        "WMT net income FY2023-2025", "TSLA", "MSFT"]
    assert [s["id"] for s in checked.sub_questions] == ["s2", "s3", "s4"]
    assert {s["round"] for s in checked.sub_questions} == {1}
    assert checked.notes == [
        "dropped an empty sub-question",
        "dropped a sub-question already asked: 'wmt NET income fy2023-2025'",
        "dropped a sub-question already asked: 'HD net income'",
        "kept 3 of 4 sub-questions",
    ]


def test_validate_plan_empty_plans():
    whole = v3.validate_plan(llm_plan(), "Q?", asked=[], round=1)
    assert whole.sub_questions == [{"id": "s1", "round": 1, "question": "Q?"}]
    assert whole.notes == ["no sub-question: the whole question is one"]
    assert v3.validate_plan(None, "Q?", asked=[], round=1).sub_questions[0]["question"] == "Q?"
    assert v3.validate_plan(llm_plan(), "Q?", asked=["x"], round=2).sub_questions == []


def sub_answer(sid="s1", status="answered", round=1, answer="A [ref]"):
    return v3.SubAnswer(id=sid, round=round, question=f"{sid}?", status=status, answer=answer,
                        missing=[], evidence=[])


def test_build_plan_message():
    assert v3.build_plan_message({"question": "Q?"}) == "Question: Q?"
    later = v3.build_plan_message({"question": "Q?", "round": 1, "knowledge": "FY2023 lowest",
                                   "missing": ["the FY2023 10-K's reasons"],
                                   "sub_answers": [sub_answer(status="partial")]})
    assert "Round 2." in later and "FY2023 lowest" in later
    assert "- the FY2023 10-K's reasons" in later and "- s1 [partial]: s1?" in later


def test_retryable_allows_one_more_try_of_what_found_nothing():
    answers = [sub_answer("s1", "insufficient_evidence"), sub_answer("s2", "answered"),
               sub_answer("s3", "out_of_scope"), sub_answer("s4", "partial"),
               {**sub_answer("s5", "insufficient_evidence"), "question": "again?"},
               {**sub_answer("s6", "insufficient_evidence", round=2), "question": "Again?"}]
    assert v3.retryable(answers) == ["s1?"]  # "again?" was already retried once


def test_validate_plan_retries_a_sub_question_that_found_nothing_once():
    raw = llm_plan("HD capex FY2024", "hd capex fy2024", "WMT capex FY2024")
    checked = v3.validate_plan(raw, "Q?", asked=["HD capex FY2024", "WMT capex FY2024"],
                               round=2, retry=["HD capex FY2024"])
    assert [s["question"] for s in checked.sub_questions] == ["HD capex FY2024"]
    assert [s["id"] for s in checked.sub_questions] == ["s3"]
    assert checked.notes == [
        "retry of a sub-question that found nothing: 'HD capex FY2024'",
        "dropped a sub-question already asked: 'hd capex fy2024'",
        "dropped a sub-question already asked: 'WMT capex FY2024'",
    ]


def test_plan_node():
    ok = v3.plan({"question": "Q?"}, llm=FakeLLM(llm_plan("a", "b")), system_prompt="sys")
    assert ok["next"] == "sub_agent" and ok["round"] == 1
    assert [s["id"] for s in ok["planned"]] == ["s1", "s2"] and ok["plan_notes"] == []

    out = v3.plan({"question": "Q?"}, llm=FakeLLM(llm_plan(companies=["Apple"])),
                  system_prompt="sys")
    assert out["status"] == "out_of_scope" and out["next"] == "end"
    assert "(Apple is not covered)" in out["answer"]
    assert out["plan_notes"] == [
        "round 1: out of scope: names a company the course does not cover: Apple"]

    state = {"question": "Q?", "round": 1, "knowledge": "k", "sub_answers": [sub_answer()]}
    empty = v3.plan(state, llm=FakeLLM(llm_plan("s1?")), system_prompt="sys")
    assert empty["next"] == "end" and empty["status"] == "partial" and empty["round"] == 2
    assert empty["answer"].startswith("Stopped: nothing new to ask.")

    found_nothing = {**state, "sub_answers": [sub_answer(status="insufficient_evidence")]}
    retry = v3.plan(found_nothing, llm=FakeLLM(llm_plan("s1?")), system_prompt="sys")
    assert retry["next"] == "sub_agent"
    assert retry["planned"] == [{"id": "s2", "round": 2, "question": "s1?"}]
    assert retry["plan_notes"] == ["round 2: retry of a sub-question that found nothing: 's1?'"]


def test_fan_out():
    subs = [v3.SubQuestion(id="s1", round=1, question="a"),
            v3.SubQuestion(id="s2", round=1, question="b")]
    assert v3.fan_out({"next": "end", "planned": subs}) == END
    sends = v3.fan_out({"next": "sub_agent", "planned": subs})
    assert sends == [Send("sub_agent", subs[0]), Send("sub_agent", subs[1])]


# --- v3: sub-agent ----------------------------------------------------------


class FakeSubAgent:
    """Stands in for Module 3's compiled agent: a status and an answer per question."""

    def __init__(self, replies):
        self.replies, self.questions, self._lock = replies, [], threading.Lock()

    def invoke(self, inputs):
        with self._lock:
            self.questions.append(inputs["question"])
        reply = self.replies[inputs["question"]]
        if isinstance(reply, Exception):
            raise reply
        return reply


def test_sub_agent_passes_the_status_up_and_never_raises():
    task = v3.SubQuestion(id="s2", round=1, question="Apple?")
    agent = FakeSubAgent({"Apple?": {"status": "out_of_scope", "answer": "I can only..."},
                          "boom?": RuntimeError("provider down")})
    [declined] = v3.sub_agent(task, agent=agent)["sub_answers"]
    assert declined == {"id": "s2", "round": 1, "question": "Apple?", "status": "out_of_scope",
                        "answer": "I can only...", "missing": [], "evidence": []}
    [failed] = v3.sub_agent({**task, "question": "boom?"}, agent=agent)["sub_answers"]
    assert failed["status"] == "insufficient_evidence"
    assert failed["answer"] == "The agent failed: provider down"


# --- v3: join ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("coverage", "statuses", "status"),
    [
        ("full", ["answered", "partial"], "answered"),
        ("partial", ["answered"], "partial"),
        ("full", ["answered", "out_of_scope"], "partial"),
        ("none", ["answered"], "insufficient_evidence"),
        ("full", ["insufficient_evidence"], "insufficient_evidence"),
        ("none", ["out_of_scope", "out_of_scope"], "out_of_scope"),
    ],
)
def test_final_status(coverage, statuses, status):
    answers = [sub_answer(f"s{i}", s) for i, s in enumerate(statuses, 1)]
    assert v3.final_status(coverage, answers) == status


def join_decision(decision, answer=None, missing=(), coverage="full"):
    return v3.JoinDecision(knowledge="k2", missing=list(missing), answer=answer,
                           coverage=coverage, decision=decision)


@pytest.mark.parametrize(
    ("decision", "round", "move", "why"),
    [
        (join_decision("answer", "A"), 2, "end", "answered"),
        (join_decision("answer"), 1, "stop", "answer chosen, none written"),
        (join_decision("replan", missing=["x"]), 1, "plan", "replan: 1 item(s) missing"),
        (join_decision("replan", missing=["x"]), 2, "stop", "round budget spent (2 rounds)"),
    ],
)
def test_next_after_join(decision, round, move, why):
    assert v3.next_after_join(decision, round=round, max_rounds=2) == (move, why)


def test_build_join_message_shows_this_round_only():
    state = {"question": "Q?", "round": 2, "knowledge": "k1",
             "sub_answers": [sub_answer("s1", answer="old"), sub_answer("s2", round=2,
                                                                         answer="new")]}
    message = v3.build_join_message(state, last_round=True)
    assert "Knowledge from earlier rounds:\nk1" in message
    assert "s2 [answered]: s2?\nnew" in message and "old" not in message
    assert message.endswith("you must choose `answer`.")
    assert "last round" not in v3.build_join_message(state, last_round=False)


def test_join_node():
    state = {"question": "Q?", "round": 1, "knowledge": "",
             "sub_answers": [sub_answer("s1"), sub_answer("s2", "out_of_scope")]}
    out = v3.join(state, llm=FakeLLM(join_decision("answer", "A [ref]")))
    assert out == {"knowledge": "k2", "missing": [], "answer": "A [ref]", "status": "partial",
                   "next": "end", "join_log": ["round 1: answer -> end: answered"]}

    out = v3.join(state, llm=FakeLLM(join_decision("replan", missing=["the 10-K"])))
    assert out["next"] == "plan" and out["missing"] == ["the 10-K"] and "answer" not in out

    out = v3.join({**state, "round": 2}, llm=FakeLLM(join_decision("replan", missing=["x"])))
    assert out["next"] == "end" and out["status"] == "partial"
    assert out["answer"] == "Stopped: round budget spent (2 rounds). What is known so far:\nk2"


# --- v3: the graph ----------------------------------------------------------


def test_v3_graph_fans_out_and_replans_once():
    llm = FakeLLM(
        llm_plan("WMT net income FY2023-2025?", "HD net income FY2023-2025?",
                 companies=["Walmart", "Home Depot"]),
        join_decision("replan", missing=["the FY2023 10-K's reasons"], coverage="partial"),
        llm_plan("What drove WMT's FY2023 decrease?"),
        join_decision("answer", "FY2023, because... [ref]"),
    )
    agent = FakeSubAgent({
        "WMT net income FY2023-2025?": {"status": "answered", "answer": "lowest in FY2023"},
        "HD net income FY2023-2025?": {"status": "answered", "answer": "..."},
        "What drove WMT's FY2023 decrease?": {"status": "answered", "answer": "opioid charges"},
    })
    graph = StateGraph(v3.PlanExecuteState)
    graph.add_node("plan", partial(v3.plan, llm=llm, system_prompt=v3.build_planner_prompt()))
    graph.add_node("sub_agent", partial(v3.sub_agent, agent=agent))
    graph.add_node("join", partial(v3.join, llm=llm))
    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", v3.fan_out, ["sub_agent", END])
    graph.add_edge("sub_agent", "join")
    graph.add_conditional_edges("join", v3.route, {"plan": "plan", "end": END})
    out = graph.compile().invoke({"question": "Q?"})

    assert out["status"] == "answered" and out["answer"] == "FY2023, because... [ref]"
    assert sorted((a["id"], a["round"]) for a in out["sub_answers"]) == [
        ("s1", 1), ("s2", 1), ("s3", 2)]
    assert out["join_log"] == ["round 1: replan -> plan: replan: 1 item(s) missing",
                               "round 2: answer -> end: answered"]
    # the second planner call saw what round 1 found and asked
    assert "Already asked:\n- s1 [answered]" in llm.prompts[2][1].content
    assert "- the FY2023 10-K's reasons" in llm.prompts[2][1].content


def test_v3_graph_declines_without_a_sub_agent():
    agent = FakeSubAgent({})
    graph = StateGraph(v3.PlanExecuteState)
    graph.add_node("plan", partial(v3.plan, llm=FakeLLM(llm_plan(companies=["Apple"])),
                                   system_prompt="sys"))
    graph.add_node("sub_agent", partial(v3.sub_agent, agent=agent))
    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", v3.fan_out, ["sub_agent", END])
    graph.add_edge("sub_agent", END)
    out = graph.compile().invoke({"question": "Apple's revenue?"})
    assert out["status"] == "out_of_scope" and agent.questions == []
