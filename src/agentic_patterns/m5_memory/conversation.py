"""Thread memory: a conversation of several turns around the research agent (SOURCE_MAP [S5.2]).

Invoked twice, a graph meets two strangers: its state ends with the run. Compiled with a
checkpointer, it saves its state after every node under the run's `thread_id`, and the next
invocation on the same `thread_id` starts from the saved state. What the thread should keep is a
choice. Here it keeps the conversation (`messages`), not the research: Module 2's agent runs
inside the `research` node with a fresh state every turn, so its attempts and evidence never pile
up across questions.

    START → rewrite → research → END

`rewrite` turns a follow-up ("And Home Depot's?") into a question that stands alone, from the
conversation so far; the first message of a thread has nothing to resolve and costs no call.
`research` hands that question to the agent and adds its answer to the conversation.
"""

from collections.abc import Callable, Mapping, Sequence
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph.message import add_messages

# The course's own types the agent's state holds. The agent runs inside a node of a checkpointed
# graph, so its state is checkpointed too, and LangGraph's serializer refuses to restore a type
# nobody registered (it logs "Blocked deserialization" and leaves a plain dict).
STATE_TYPES = [
    ("agentic_patterns.common.analysis", "QueryAnalysis"),
    ("agentic_patterns.common.retrieval", "RetrievedChunk"),
    ("agentic_patterns.common.retrieval", "ReportedFact"),
]


def thread_checkpointer() -> InMemorySaver:
    """An in-memory checkpointer allowed to restore the course's typed state: the analysis and
    the evidence items."""
    return InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=STATE_TYPES))


class ConversationState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]  # the conversation: what the thread keeps
    question: str  # this turn's question, standing alone
    status: str  # this turn's honest status


REWRITE_PROMPT = """You prepare questions for a team of financial analysts who answer from
companies' annual reports. Rewrite the user's last message as one question that stands alone:
take the company, the fiscal year and the figure it leaves implicit from the conversation. Keep
everything the message says. If it already stands alone, return it unchanged. Return only the
question."""

HISTORY_MESSAGES = 6  # what the rewrite reads: the thread keeps everything, the prompt does not


def is_follow_up(messages: Sequence[AnyMessage]) -> bool:
    """A message with earlier turns to be read against. The first message of a thread has none."""
    return len(messages) > 1


def history_text(messages: Sequence[AnyMessage], last: int = HISTORY_MESSAGES) -> str:
    """The most recent turns before the last message, one line each."""
    return "\n".join(
        f"{'User' if m.type == 'human' else 'Assistant'}: {' '.join(m.text.split())}"
        for m in messages[:-1][-last:]
    )


def rewrite(state: ConversationState, *, llm) -> dict:
    """Node: this turn's question, standing alone. No call on the first message of a thread."""
    messages = state["messages"]
    said = messages[-1].text.strip()
    if not is_follow_up(messages):
        return {"question": said}
    question = llm.invoke([
        SystemMessage(REWRITE_PROMPT),
        HumanMessage(f"Conversation so far:\n{history_text(messages)}\n\nLast message: {said}"),
    ]).text.strip()
    return {"question": question or said}


def research(state: ConversationState, *, run: Callable[[str], Mapping[str, Any]]) -> dict:
    """Node: `run(question)` runs the research agent and returns its final state, for instance
    `lambda q: agent.invoke({"question": q})`. Its answer joins the conversation."""
    final = run(state["question"])
    return {"messages": [AIMessage(final["answer"])], "status": final["status"]}
