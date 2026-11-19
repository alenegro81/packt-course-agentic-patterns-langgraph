"""Module 2a: the classic ReAct loop, as a two-node graph with the guards real use needed.

`call_model` asks the model (tools bound) for the next step; `run_tools` runs the calls it made
and appends one `ToolMessage` each; the loop ends when the model makes no tool call. The guards
(SOURCE_MAP [S2.2]): a cap on rounds, a cap on calls per round, duplicate calls and unknown tools
answered with a message instead of run, and tool failures turned into text the model can read.
`stopped_because` is the honest exit reason. The notebook wires the graph:

    call_model --after_model--> run_tools --after_tools--> call_model
              \\-> END ("done")            \\-> END ("round_budget")

Adapted from graphrag-benchmark `agent/sharadar_analyst/sharadar_analyst_nodes.py`
(`run_sub_question`), where the same loop is a plain Python loop inside a node.
"""

import json
from collections.abc import Collection, Mapping, Sequence
from typing import Any

from langchain_core.messages import SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, MessagesState

from agentic_patterns.common.tools import MODULE_2_STRATEGY_PROMPT

REACT_PROMPT = (
    MODULE_2_STRATEGY_PROMPT
    + """

When you have what the question needs, answer it. Cite each figure and passage you use by its \
reference in square brackets, exactly as the tool gave it (e.g. [WMT FY2025 NetIncomeLoss]). If \
the tools have no data for part of the question, say so; do not use outside knowledge."""
)


class LoopState(MessagesState):
    rounds: int  # model calls so far
    seen: list[str]  # call_key of every call actually run
    stopped_because: str  # "" while running | "done" | "round_budget"


def call_key(name: str, args: Mapping[str, Any]) -> str:
    """'get_figures({"company": "WMT", ...})': equal for equal calls, whatever the argument
    order."""
    return f"{name}({json.dumps(args, sort_keys=True, default=str)})"


def screen_call(
    name: str,
    args: Mapping[str, Any],
    *,
    index: int,
    seen: Collection[str],
    known: Collection[str],
    max_calls_per_round: int,
) -> str | None:
    """Why the `index`-th call of a round must not run, or None to run it. The reason is sent
    back to the model in place of a result."""
    if index >= max_calls_per_round:
        return f"Not run: at most {max_calls_per_round} calls per round."
    if name not in known:
        return f"Not run: there is no tool {name!r}. Tools: {', '.join(sorted(known))}."
    if call_key(name, args) in seen:
        return "Not run: the same call (tool and arguments) was already made; you have its result."
    return None


def run_call(tool: BaseTool, call: Mapping[str, Any]) -> ToolMessage:
    """Run one tool call. A failure (bad arguments, a service down) becomes the message's text,
    so the model can read it and recover."""
    try:
        return tool.invoke({**call, "type": "tool_call"})
    except Exception as exc:  # noqa: BLE001 — every failure goes back to the model as text
        return ToolMessage(
            f"Error: {type(exc).__name__}: {exc}"[:1000],
            tool_call_id=call["id"],
            name=call["name"],
            status="error",
        )


def call_model(state: LoopState, *, llm_with_tools, system_prompt: str = REACT_PROMPT) -> dict:
    """Node: one model turn. No tool call means the model has answered."""
    ai = llm_with_tools.invoke([SystemMessage(system_prompt), *state["messages"]])
    return {
        "messages": [ai],
        "rounds": state.get("rounds", 0) + 1,
        "stopped_because": "" if ai.tool_calls else "done",
    }


def run_tools(
    state: LoopState, *, tools: Sequence[BaseTool], max_rounds: int, max_calls_per_round: int = 4
) -> dict:
    """Node: run the last turn's tool calls, one ToolMessage each, through the guards; stop when
    the round budget is spent."""
    by_name = {t.name: t for t in tools}
    seen = list(state.get("seen", []))
    messages = []
    for i, call in enumerate(state["messages"][-1].tool_calls):
        call = {**call, "id": call.get("id") or f"call_{state.get('rounds', 0)}_{i}"}
        reason = screen_call(
            call["name"], call["args"], index=i, seen=seen, known=by_name,
            max_calls_per_round=max_calls_per_round,
        )
        if reason:
            messages.append(ToolMessage(reason, tool_call_id=call["id"], name=call["name"]))
            continue
        seen.append(call_key(call["name"], call["args"]))
        messages.append(run_call(by_name[call["name"]], call))
    stopped = "round_budget" if state.get("rounds", 0) >= max_rounds else ""
    return {"messages": messages, "seen": seen, "stopped_because": stopped}


def after_model(state: LoopState) -> str:
    return END if state["stopped_because"] else "run_tools"


def after_tools(state: LoopState) -> str:
    return END if state["stopped_because"] else "call_model"
