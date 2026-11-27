"""A scripted chat model and fake tools for node tests: no provider, no I/O."""

from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from agentic_patterns.common.retrieval import ReportedFact, RetrievedChunk
from agentic_patterns.common.tools import ToolResult


class FakeLLM:
    """Returns the scripted replies in order: AIMessages for `invoke` (also after `bind_tools`),
    schema instances for `with_structured_output(...).invoke`. Records every prompt."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []
        self.bound = None

    def bind_tools(self, tools):
        self.bound = [t.name for t in tools]
        return self

    def with_structured_output(self, schema):
        return self

    def invoke(self, messages):
        self.prompts.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def batch(self, inputs, return_exceptions=False):
        """In order, one reply each; a scripted exception is returned, as `batch` does with
        `return_exceptions=True`."""
        out = []
        for messages in inputs:
            try:
                out.append(self.invoke(messages))
            except Exception as exc:
                if not return_exceptions:
                    raise
                out.append(exc)
        return out


def ai(text="", *calls):
    """An AIMessage with tool calls given as (name, args) pairs."""
    return AIMessage(
        content=text,
        tool_calls=[{"name": n, "args": a, "id": f"id{i}"} for i, (n, a) in enumerate(calls)],
    )


def chunk(seq, ticker="TSLA", fy=2025, item="1A", text=None):
    return RetrievedChunk(
        f"acc#{seq:04d}", text or f"passage {seq}", ticker, fy, item, "Risk Factors", 0.9, seq
    )


def fact(ticker="WMT", fy=2025, concept="NetIncomeLoss", value=19_436e6):
    return ReportedFact(ticker, concept, "Net income", fy, value, "USD", f"{fy}-01-31")


@tool(response_format="content_and_artifact")
def fake_search(query: str) -> tuple[str, ToolResult]:
    """Fake search: chunks 1 and 2 for any query except 'none'."""
    result = ToolResult([chunk(1), chunk(2)] if query != "none" else [], [])
    return result.render(), result


@tool(response_format="content_and_artifact")
def fake_figures(company: str) -> tuple[str, ToolResult]:
    """Fake figures: one WMT fact, with a note."""
    result = ToolResult([fact()], ["a note"])
    return result.render(), result


@tool
def broken(x: int) -> str:
    """Always fails."""
    raise RuntimeError("service down")


FAKE_TOOLS = [fake_search, fake_figures, broken]
