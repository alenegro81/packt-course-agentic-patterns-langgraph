"""Module 5: the decision trace (records, `describe`, `outcome_of_run`, `run_traced`), the
conversation (thread memory) and the provider adapters. No Neo4j: `run_traced` writes to a
fake port."""

import asyncio
import logging
import operator
import threading
from functools import partial
from types import SimpleNamespace
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph

from agentic_patterns.common.analysis import QueryAnalysis
from agentic_patterns.m2_react.extended.nodes import execute
from agentic_patterns.m2_react.extended.state import CallRecord
from agentic_patterns.m5_memory.conversation import (
    ConversationState,
    history_text,
    is_follow_up,
    research,
    rewrite,
    thread_checkpointer,
)
from agentic_patterns.m5_memory.port import MemoryPort
from agentic_patterns.m5_memory.providers import to_langchain
from agentic_patterns.m5_memory.trace import (
    RunOutcome,
    StepRecord,
    cited_refs,
    describe,
    evidence_keys,
    outcome_of_run,
    run_traced,
)
from tests.unit.llm_fakes import FAKE_TOOLS, FakeLLM, ai, chunk, fact

# --- evidence ---------------------------------------------------------------


def test_evidence_keys_finds_chunks_by_id_and_facts_by_ticker_concept_year():
    chunks, facts = evidence_keys([chunk(1), fact(), chunk(2)])
    assert chunks == ["acc#0001", "acc#0002"]
    assert facts == [{"ticker": "WMT", "concept": "NetIncomeLoss", "fiscal_year": 2025}]


def test_cited_refs_keeps_the_refs_the_answer_contains():
    refs = ["WMT FY2025 NetIncomeLoss", "WMT FY2024 NetIncomeLoss", "TSLA FY2025 10-K Item 1A #0001"]
    answer = "Net income was $19.4B [WMT FY2025 NetIncomeLoss; TSLA FY2025 10-K Item 1A #0001]."
    assert cited_refs(answer, refs) == [refs[0], refs[2]]


def test_execute_records_which_call_found_which_refs():
    out = execute({"planned": [{"name": "fake_search", "args": {"query": "x"}, "id": "1"},
                               {"name": "fake_search", "args": {"query": "none"}, "id": "2"}]},
                  tools=FAKE_TOOLS)
    assert [a["refs"] for a in out["attempts"]] == [[chunk(1).ref, chunk(2).ref], []]


# --- describe ---------------------------------------------------------------


def _analysis():
    return QueryAnalysis(reasoning="Walmart, FY2025.", companies=["Walmart"], fiscal_years=[2025],
                         metrics=["net income"], search_query="net income",
                         in_annual_report=True)


def _record(tool="fake_search", args=None, ran=True, refs=()):
    return CallRecord(tool=tool, args=args or {"query": "x"}, ran=ran, new=len(refs),
                      outcome="o", refs=list(refs))


def test_describe_analyse_touches_the_companies():
    step = describe("analyse", {"analysis": _analysis(), "tickers": ["WMT"],
                                "fiscal_years": [2025], "next": "retrieve"},
                    known={}, duration_ms=12)
    assert step == StepRecord(node="analyse", thought="Walmart, FY2025.",
                              action="analyse -> retrieve",
                              observation="companies: WMT; years: FY2025", tickers=("WMT",),
                              duration_ms=12)


def test_describe_strategy_records_the_thinking_and_the_planned_calls():
    step = describe("strategy", {"thinking": "MISSING: x", "next": "answer",
                                 "retrieval_stop": "no_more_calls", "planned": []}, known={})
    assert step.thought == "MISSING: x"
    assert step.action == "plan: no calls"
    assert step.observation == "next: answer (no_more_calls)"


def test_describe_execute_links_each_call_to_the_evidence_it_found():
    a, b = chunk(1), chunk(2, ticker="WMT")
    known = {a.ref: a, b.ref: b}
    update = {"attempts": [_record(refs=[a.ref]), _record(ran=False), _record(refs=[b.ref])],
              "evidence": [a, b]}
    step = describe("execute", update, known=known)
    assert [c.status for c in step.tool_calls] == ["success", "cancelled", "success"]
    assert [c.evidence for c in step.tool_calls] == [(a,), (), (b,)]
    assert step.tickers == ("TSLA", "WMT")
    assert step.action == "execute 3 call(s)"


def test_describe_evaluate_keeps_feedback_and_knowledge():
    step = describe("evaluate", {"feedback": "call get_figures", "knowledge": "k",
                                 "next": "strategy", "retrieval_stop": ""}, known={})
    assert (step.thought, step.action, step.observation) == (
        "call get_figures", "grade -> strategy", "k")


def test_describe_answer_cites_only_known_refs():
    f, c = fact(), chunk(1)
    update = {"answer": f"Net income [{f.ref}].", "status": "answered"}
    step = describe("answer", update, known={f.ref: f, c.ref: c})
    assert step.cited == (f,) and step.tickers == ("WMT",)
    assert step.action == "answer -> answered"


def test_describe_an_unknown_node_records_its_keys():
    step = describe("await_user", {"turns": 1, "question": "q"}, known={})
    assert (step.action, step.observation) == ("await_user", "question, turns")


# --- outcome ----------------------------------------------------------------


def test_outcome_success_only_when_answered():
    out = outcome_of_run({"status": "answered", "answer": "A", "rounds": 2, "evidence": [1, 2]},
                         {"llm_calls": 5})
    assert out == RunOutcome(success=True, summary="A", error_kind=None,
                             metrics={"rounds": 2.0, "evidence": 2.0, "llm_calls": 5.0})


def test_outcome_carries_the_honest_status_as_error_kind():
    out = outcome_of_run({"status": "partial", "answer": "half"}, {})
    assert (out.success, out.error_kind, out.summary) == (False, "partial", "half")
    declined = outcome_of_run({"status": "out_of_scope"}, {})
    assert declined.summary == "out_of_scope"


# --- run_traced -------------------------------------------------------------


class FakePort:
    def __init__(self):
        self.calls: list[tuple[str, Any]] = []

    def start_trace(self, *, session_id, task):
        self.calls.append(("start", (session_id, task)))
        return "t1"

    def add_step(self, trace_id, step):
        self.calls.append(("step", step))
        return f"s{len(self.calls)}"

    def complete_trace(self, trace_id, outcome):
        self.calls.append(("complete", outcome))

    def add_message(self, *, session_id, role, content, mentions=()):
        self.calls.append(("message", (role, content, tuple(mentions))))
        return f"m-{role}"

    def link_trace_to_message(self, trace_id, message_id):
        self.calls.append(("link", (trace_id, message_id)))


class TinyState(TypedDict, total=False):
    question: str
    tickers: list[str]
    evidence: Annotated[list, operator.add]
    attempts: Annotated[list, operator.add]
    answer: str
    status: str


def _tiny_app():
    item = fact()

    def find(state):
        return {"tickers": ["WMT"], "evidence": [item],
                "attempts": [_record(tool="get_figures", refs=[item.ref])]}

    def answer(state):
        return {"answer": f"Net income [{item.ref}].", "status": "answered"}

    builder = StateGraph(TinyState)
    builder.add_node("execute", find)
    builder.add_node("answer", answer)
    builder.add_edge(START, "execute")
    builder.add_edge("execute", "answer")
    builder.add_edge("answer", END)
    return builder.compile(), item


def test_run_traced_writes_one_step_per_node_then_the_outcome_and_messages():
    app, item = _tiny_app()
    port = FakePort()
    run = run_traced(app, "Walmart net income?", port, session_id="s")
    kinds = [kind for kind, _ in port.calls]
    assert kinds == ["start", "step", "step", "complete", "message", "link", "message"]
    steps = [payload for kind, payload in port.calls if kind == "step"]
    assert [s.node for s in steps] == ["execute", "answer"]
    assert steps[0].tool_calls[0].evidence == (item,)
    assert steps[1].cited == (item,)
    assert all(isinstance(s.duration_ms, int) for s in steps)
    assert run.outcome.success and run.state["status"] == "answered"
    assert port.calls[4][1] == ("user", "Walmart net income?", ("WMT",))
    assert port.calls[5][1] == ("t1", "m-user")


def test_run_traced_without_messages_stops_at_the_outcome():
    app, _ = _tiny_app()
    port = FakePort()
    run_traced(app, "q", port, session_id="s", messages=False)
    assert [kind for kind, _ in port.calls][-1] == "complete"


# --- providers --------------------------------------------------------------


def test_to_langchain_maps_roles():
    messages = [SimpleNamespace(role=r, content=r.upper()) for r in ("system", "user", "tool")]
    assert to_langchain(messages) == [("system", "SYSTEM"), ("user", "USER"), ("user", "TOOL")]


# --- thread memory: a conversation ------------------------------------------


def test_is_follow_up_only_with_earlier_turns():
    assert not is_follow_up([HumanMessage("Walmart net income?")])
    assert is_follow_up([HumanMessage("Walmart net income?"), AIMessage("$19.4B"),
                         HumanMessage("And Home Depot's?")])


def test_history_text_keeps_the_recent_turns_before_the_last_message():
    messages = [HumanMessage(f"q{i}") if i % 2 == 0 else AIMessage(f"a{i}") for i in range(9)]
    assert history_text(messages, last=3) == "Assistant: a5\nUser: q6\nAssistant: a7"
    assert history_text(messages[:1]) == ""


def test_rewrite_makes_no_call_on_the_first_message():
    llm = FakeLLM()
    assert rewrite({"messages": [HumanMessage(" Walmart net income? ")]}, llm=llm) == {
        "question": "Walmart net income?"}
    assert llm.prompts == []


def test_rewrite_reads_the_conversation_for_a_follow_up():
    llm = FakeLLM(ai(" What was Home Depot's net income in fiscal 2025? "))
    messages = [HumanMessage("What was Walmart's net income in fiscal 2025?"),
                AIMessage("$19.4 billion"), HumanMessage("And Home Depot's?")]
    out = rewrite({"messages": messages}, llm=llm)
    assert out == {"question": "What was Home Depot's net income in fiscal 2025?"}
    prompt = llm.prompts[0][1].content
    assert "User: What was Walmart's net income" in prompt and "Assistant: $19.4 billion" in prompt
    assert prompt.endswith("Last message: And Home Depot's?")


def test_research_adds_the_answer_to_the_conversation():
    out = research({"question": "q"}, run=lambda q: {"answer": f"answer to {q}",
                                                       "status": "answered"})
    assert out["status"] == "answered"
    assert [m.content for m in out["messages"]] == ["answer to q"]


class PileState(TypedDict, total=False):
    question: str
    seen: Annotated[list, operator.add]
    answer: str
    status: str


def _pile_agent():
    """A tiny agent with a reducer: `seen` would pile up if its state outlived a turn."""
    builder = StateGraph(PileState)
    builder.add_node("answer", lambda s: {"seen": [s["question"]], "evidence": [],
                                          "answer": f"{len(s.get('seen', [])) + 1} seen: "
                                                    f"{s['question']}", "status": "answered"})
    builder.add_edge(START, "answer")
    builder.add_edge("answer", END)
    return builder.compile()


def _conversation(llm, run):
    builder = StateGraph(ConversationState)
    builder.add_node("rewrite", partial(rewrite, llm=llm))
    builder.add_node("research", partial(research, run=run))
    builder.add_edge(START, "rewrite")
    builder.add_edge("rewrite", "research")
    builder.add_edge("research", END)
    return builder.compile(checkpointer=thread_checkpointer())


def test_the_thread_keeps_the_conversation_and_the_agent_starts_fresh_each_turn():
    agent = _pile_agent()
    llm = FakeLLM(ai("Home Depot net income FY2025?"))
    app = _conversation(llm, lambda q: agent.invoke({"question": q}))
    config = {"configurable": {"thread_id": "a"}}
    app.invoke({"messages": [HumanMessage("Walmart net income FY2025?")]}, config)
    done = app.invoke({"messages": [HumanMessage("And Home Depot's?")]}, config)
    assert [m.content for m in done["messages"]] == [
        "Walmart net income FY2025?", "1 seen: Walmart net income FY2025?",
        "And Home Depot's?", "1 seen: Home Depot net income FY2025?"]
    assert len(llm.prompts) == 1  # the first turn needed no rewrite
    other = app.invoke({"messages": [HumanMessage("And Home Depot's?")]},
                       {"configurable": {"thread_id": "b"}})
    assert other["question"] == "And Home Depot's?"  # a new thread has no history


def test_the_thread_checkpointer_restores_the_course_state_types(caplog):
    saver = thread_checkpointer()
    value = {"analysis": _analysis(), "evidence": [chunk(1), fact()]}
    with caplog.at_level(logging.WARNING):
        restored = saver.serde.loads_typed(saver.serde.dumps_typed(value))
    assert restored == value
    assert "Blocked" not in caplog.text


def test_run_traced_inside_a_conversation_traces_each_turn_into_one_session():
    agent, _ = _tiny_app()
    port = FakePort()
    llm = FakeLLM(ai("Walmart net income in fiscal 2024?"))
    app = _conversation(llm, lambda q: run_traced(agent, q, port, session_id="chat").state)
    config = {"configurable": {"thread_id": "chat"}}
    app.invoke({"messages": [HumanMessage("Walmart net income?")]}, config)
    done = app.invoke({"messages": [HumanMessage("And in fiscal 2024?")]}, config)
    assert done["status"] == "answered"
    assert [p[1] for k, p in port.calls if k == "start"] == [
        "Walmart net income?", "Walmart net income in fiscal 2024?"]
    assert [k for k, _ in port.calls].count("complete") == 2


# --- port -------------------------------------------------------------------


def test_a_failed_trace_write_is_logged_not_raised(caplog):
    port = MemoryPort.__new__(MemoryPort)  # no connection: only the loop `_safe` runs on
    port._loop = asyncio.new_event_loop()
    worker = threading.Thread(target=port._loop.run_forever, daemon=True)
    worker.start()

    async def write():
        raise RuntimeError("Neo4j down")

    try:
        with caplog.at_level(logging.WARNING):
            assert port._safe("add_step(execute)", write()) is None
        assert "add_step(execute) failed: Neo4j down" in caplog.text
    finally:
        port._loop.call_soon_threadsafe(port._loop.stop)
        worker.join(timeout=5)
