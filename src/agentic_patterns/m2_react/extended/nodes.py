"""Nodes and routing of the extended ReAct agent.

Each node is a plain function `state -> partial update`, callable in a notebook without the
graph; models, tools and budgets are keyword arguments bound with `functools.partial`. Nodes
decide and write `next`; the one router, `route`, only reads it. `analyse` and `decline` come
from `common`.

Adapted from packt-course-beyond-graphrag `agent/nodes.py` and graphrag-benchmark
`agent/advanced_question_answering/retrieval_nodes.py` (`retriever_strategy_agent_node`: the
<thinking> block, the fallback call, stopping when the model makes no call once knowledge exists).
"""

import re
from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolCall
from langchain_core.tools import BaseTool

from agentic_patterns.common.answers import (
    GroundedAnswer,
    insufficient_message,
    status_of,
)
from agentic_patterns.common.tools import Evidence, ToolResult
from agentic_patterns.m2_react.extended.prompts import (
    ANSWER_PROMPT,
    STRATEGY_RULES,
    build_answer_message,
    build_grade_message,
    build_strategy_message,
)
from agentic_patterns.m2_react.extended.state import CallRecord, ExtendedState, RetrievalGrade
from agentic_patterns.m2_react.loop import call_key, run_call, screen_call

_THINKING = re.compile(r"<thinking>(.*?)(?:</thinking>|$)", re.DOTALL)


def extract_thinking(text: str) -> str:
    """The <thinking> block of a strategy turn; without the tags, whatever text came with the
    calls."""
    match = _THINKING.search(text or "")
    return (match.group(1) if match else text or "").strip()[:3000]


def fallback_call(state: Mapping[str, Any]) -> ToolCall:
    """The call made when the model plans none before anything is known: a wide semantic
    search for the question itself, filtered to its companies."""
    return ToolCall(
        name="semantic_search",
        args={"query": state["question"], "companies": state.get("tickers") or None, "k": 10},
        id=f"fallback_{state.get('rounds', 0)}",
    )


def strategy(state: ExtendedState, *, llm, tools: Sequence[BaseTool], prompt: str) -> dict:
    """Node: the model plans the next tool calls (and writes its <thinking>) but runs nothing.
    No call before any knowledge: the fallback search. No call once knowledge exists: the model
    sees nothing more to retrieve, so go and answer."""
    ai = llm.bind_tools(tools).invoke(
        [
            SystemMessage(prompt + "\n\n" + STRATEGY_RULES),
            HumanMessage(build_strategy_message(state)),
        ]
    )
    update: dict[str, Any] = {
        "rounds": state.get("rounds", 0) + 1,
        "thinking": extract_thinking(ai.text),
        "planned": [ToolCall(name=c["name"], args=c["args"], id=c["id"]) for c in ai.tool_calls],
        "next": "execute",
    }
    if not update["planned"]:
        if state.get("knowledge"):
            update |= {"next": "answer", "retrieval_stop": "no_more_calls"}
        else:
            update["planned"] = [fallback_call(state)]
    return update


def outcome_of(fresh: Sequence[Evidence], notes: Sequence[str]) -> str:
    """The attempt-log line of a call that ran: its new results and where they came from, and
    its first note (concept names, a year outside the data, ...)."""
    note = notes[0][:200] if notes else ""
    if not fresh:
        return f"no new results: {note}" if note else "no new results"
    sources = list(dict.fromkeys(item.source for item in fresh))
    listed = ", ".join(sources[:4]) + (" ..." if len(sources) > 4 else "")
    return f"{len(fresh)} new result(s) from {listed}" + (f"; {note}" if note else "")


def execute(
    state: ExtendedState, *, tools: Sequence[BaseTool], max_calls_per_round: int = 4
) -> dict:
    """Node, no model call: run the planned calls through the same guards as the 2a loop. Items
    seen in an earlier round are not shown again; every call goes into the attempt log."""
    by_name = {t.name: t for t in tools}
    seen = [call_key(a["tool"], a["args"]) for a in state.get("attempts", []) if a["ran"]]
    seen_refs = {item.ref for item in state.get("evidence", [])}
    records: list[CallRecord] = []
    new_items, blocks = [], []
    for i, call in enumerate(state.get("planned", [])):
        name, args = call["name"], call["args"]
        header = f"### {call_key(name, args)}"
        reason = screen_call(
            name, args, index=i, seen=seen, known=by_name, max_calls_per_round=max_calls_per_round
        )
        if reason:
            records.append(CallRecord(tool=name, args=args, ran=False, new=0, outcome=reason,
                                      refs=[]))
            blocks.append(f"{header}\n{reason}")
            continue
        seen.append(call_key(name, args))
        message = run_call(by_name[name], call)
        result = message.artifact if isinstance(message.artifact, ToolResult) else None
        if result is None:  # the call failed: its message is the error
            error = str(message.content)
            records.append(CallRecord(tool=name, args=args, ran=True, new=0, outcome=error[:300],
                                      refs=[]))
            blocks.append(f"{header}\n{error}")
            continue
        fresh = [item for item in result.items if item.ref not in seen_refs]
        seen_refs |= {item.ref for item in fresh}
        notes = list(result.notes)
        if repeated := len(result.items) - len(fresh):
            notes.append(f"{repeated} result(s) already seen in earlier rounds, not repeated.")
        new_items += fresh
        records.append(CallRecord(tool=name, args=args, ran=True, new=len(fresh),
                                  outcome=outcome_of(fresh, notes), refs=[i.ref for i in fresh]))
        blocks.append(f"{header}\n{ToolResult(fresh, notes).render()}")
    return {"attempts": records, "evidence": new_items, "round_results": blocks}


def next_after_grade(sufficient: bool, rounds: int, max_rounds: int) -> tuple[str, str]:
    """(next node, retrieval_stop). The grader proposes `sufficient`; the round budget is
    enforced here, never by the model."""
    if sufficient:
        return "answer", "sufficient"
    if rounds >= max_rounds:
        return "answer", "round_budget"
    return "strategy", ""


def evaluate(state: ExtendedState, *, llm, system_prompt: str, max_rounds: int) -> dict:
    """Node: the grader rewrites the growing knowledge from this round's results and judges it.
    The knowledge replaces the results: nothing after this node sees them."""
    grade = llm.with_structured_output(RetrievalGrade).invoke(
        [SystemMessage(system_prompt), HumanMessage(build_grade_message(state, max_rounds))]
    )
    next_node, stop = next_after_grade(grade.sufficient, state.get("rounds", 0), max_rounds)
    return {
        "knowledge": grade.knowledge or state.get("knowledge", ""),
        "feedback": "" if grade.sufficient else grade.feedback,
        "retrieval_stop": stop,
        "next": next_node,
    }


def answer(state: ExtendedState, *, llm) -> dict:
    """Node: answer from the knowledge only. With no evidence at all, say so without a model
    call; otherwise the model proposes coverage and Python decides the status."""
    found = {item.ticker for item in state.get("evidence", [])}
    missing = [t for t in state.get("tickers", []) if t not in found]
    if not found:
        return {
            "answer": insufficient_message(state.get("tickers", []), state.get("fiscal_years", [])),
            "status": "insufficient_evidence",
            "missing": missing,
        }
    result = llm.with_structured_output(GroundedAnswer).invoke(
        [SystemMessage(ANSWER_PROMPT), HumanMessage(build_answer_message(state, missing))]
    )
    return {
        "answer": result.answer,
        "status": status_of(result.coverage, missing),
        "missing": missing,
    }


def route(state: ExtendedState) -> str:
    """The one router: reads the `next` the last deciding node wrote."""
    return state["next"]
