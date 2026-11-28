"""Thread memory: a clarification turn with a checkpointer and `interrupt()` (SOURCE_MAP [S5.2]).

When the question names no company, the extended ReAct agent of Module 2 asks the user which one
they mean instead of declining, waits, and analyses the question again with the reply:

    analyse ─┬→ clarify → await_user → analyse          (two nodes: the version to keep)
             ├→ clarify_and_wait → analyse              (one node: re-bills the model)
             ├→ decline
             └→ strategy → ...                           (as in Module 2)

`interrupt()` pauses the graph and the checkpointer saves its state under the run's `thread_id`;
`Command(resume=reply)` resumes it. On resume the interrupted node runs again from its top. In
`clarify_and_wait` the model call sits above the `interrupt()`, so it runs (and is billed) again,
and its new question may not be the one the user answered. `clarify` (model call, no interrupt)
and `await_user` (interrupt, no model call) make the rerun free.

Adapted from MIR `src/mir/agents/graphs/intake.py` (`elicit` / `await_user`).
"""

from collections.abc import Mapping
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.types import interrupt

from agentic_patterns.common.analysis import QueryAnalysis, analyse
from agentic_patterns.common.answers import COVERED
from agentic_patterns.m2_react.extended.state import ExtendedState

CLARIFY_PROMPT = f"""The user asked a research question about companies' annual reports without
naming a company. Ask them, in one short sentence, which company they mean. The course covers:
{COVERED}."""


# The course's own types the agent's state holds: LangGraph's serializer refuses to restore a type
# nobody registered (and logs "Blocked deserialization").
STATE_TYPES = [
    ("agentic_patterns.common.analysis", "QueryAnalysis"),
    ("agentic_patterns.common.retrieval", "RetrievedChunk"),
    ("agentic_patterns.common.retrieval", "ReportedFact"),
]


def thread_checkpointer() -> InMemorySaver:
    """An in-memory checkpointer allowed to restore the course's typed state: the analysis and
    the evidence items."""
    return InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=STATE_TYPES))


class ThreadState(ExtendedState, total=False):
    clarify_question: str  # what the agent asked the user
    turns: int  # clarification turns so far


def needs_clarification(analysis: QueryAnalysis | None, turns: int, max_turns: int) -> bool:
    """Ask the user when the question is about annual reports but names no company, within the
    turn budget. A question about an uncovered company is declined, not clarified."""
    return (
        analysis is not None
        and analysis.in_annual_report
        and not analysis.companies
        and turns < max_turns
    )


def analyse_or_clarify(state: ThreadState, *, llm, max_turns: int = 2) -> dict:
    """Node: `common.analysis.analyse`, then `next = "clarify"` when the user must name a
    company."""
    update = analyse(state, llm=llm)
    if needs_clarification(update["analysis"], state.get("turns", 0), max_turns):
        update["next"] = "clarify"
    return update


def ask(state: Mapping[str, Any], *, llm) -> str:
    return llm.invoke(
        [SystemMessage(CLARIFY_PROMPT), HumanMessage(state["question"])]
    ).text.strip()


def with_reply(state: Mapping[str, Any], reply: str) -> dict:
    """The question with the user's reply, for the next analysis, and one more turn."""
    return {
        "question": f"{state['question']}\nClarification: {reply}",
        "turns": state.get("turns", 0) + 1,
    }


def clarify(state: ThreadState, *, llm) -> dict:
    """Node (two-node version): the model writes the question. No interrupt here."""
    return {"clarify_question": ask(state, llm=llm)}


def await_user(state: ThreadState) -> dict:
    """Node (two-node version): pause until the user replies. No model call: rerunning this node
    on resume costs nothing."""
    reply = interrupt({"question": state["clarify_question"]})
    return with_reply(state, reply)


def clarify_and_wait(state: ThreadState, *, llm) -> dict:
    """Node (one-node version, the mistake): the model call runs again when the graph resumes."""
    question = ask(state, llm=llm)
    reply = interrupt({"question": question})
    return {"clarify_question": question, **with_reply(state, reply)}
