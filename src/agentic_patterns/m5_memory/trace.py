"""The decision trace of a run, written from outside the graph (ADR-0009).

`run_traced` consumes the graph's update stream: after each node, `describe` turns the node's
partial update into a `StepRecord` (thought, action, observation, tool calls, evidence), and the
port writes it as a `ReasoningStep`. At the end, `outcome_of_run` turns the final state into a
`RunOutcome` carrying the honest status. The nodes never know they are traced, and a trace that
fails to write never stops the run (the port logs and carries on).

The records are plain dataclasses of course types; only `MemoryPort` knows the library's.

Adapted from graphrag-benchmark `services/context_graph.py` (what a run records) and MIR
`src/mir/memory/port.py` (the library's reasoning schema); the stream consumer is new.
"""

import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from langgraph.types import Command

from agentic_patterns.common.metering import CallMeter
from agentic_patterns.common.retrieval import ReportedFact, RetrievedChunk
from agentic_patterns.common.tools import Evidence
from agentic_patterns.m2_react.loop import call_key

if TYPE_CHECKING:
    from agentic_patterns.m5_memory.port import MemoryPort

OBSERVATION_CHARS = 2000


@dataclass(frozen=True)
class ToolCallRecord:
    tool: str
    args: dict[str, Any]
    status: str  # "success" | "cancelled" (a guard stopped it)
    outcome: str  # the attempt-log line
    evidence: tuple[Evidence, ...] = ()  # the new items it returned


@dataclass(frozen=True)
class StepRecord:
    node: str
    thought: str = ""
    action: str = ""
    observation: str = ""
    tool_calls: tuple[ToolCallRecord, ...] = ()
    cited: tuple[Evidence, ...] = ()  # evidence the answer cites
    tickers: tuple[str, ...] = ()  # companies the step touched
    duration_ms: int | None = None


@dataclass(frozen=True)
class RunOutcome:
    success: bool
    summary: str
    error_kind: str | None  # the status when not answered
    metrics: dict[str, float] = field(default_factory=dict)


@dataclass
class TracedRun:
    trace_id: str | None
    state: dict[str, Any]
    outcome: RunOutcome
    meter: CallMeter


def evidence_keys(items: Iterable[Evidence]) -> tuple[list[str], list[dict[str, Any]]]:
    """How each item is found in the course graph: chunk ids, and (ticker, concept, fiscal_year)
    for reported figures."""
    chunks, facts = [], []
    for item in items:
        if isinstance(item, RetrievedChunk):
            chunks.append(item.id)
        elif isinstance(item, ReportedFact):
            facts.append({"ticker": item.ticker, "concept": item.concept,
                          "fiscal_year": item.fiscal_year})
    return chunks, facts


def cited_refs(answer: str, refs: Iterable[str]) -> list[str]:
    """The refs the answer cites, in the order given."""
    return [ref for ref in refs if ref in answer]


def _tickers(items: Iterable[Evidence]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(item.ticker for item in items))


def describe(
    node: str,
    update: Mapping[str, Any],
    *,
    known: Mapping[str, Evidence],
    duration_ms: int | None = None,
) -> StepRecord:
    """One node's update as a trace step. `known` is every evidence item seen so far, by ref,
    so tool calls and citations can point at the items themselves. A node this function does not
    know is recorded by name with the keys it wrote."""
    step = {"node": node, "duration_ms": duration_ms}
    if node == "analyse":
        analysis = update.get("analysis")
        tickers = update.get("tickers") or []
        years = ", ".join(f"FY{y}" for y in update.get("fiscal_years") or [])
        return StepRecord(
            **step,
            thought=analysis.reasoning if analysis else "",
            action=f"analyse -> {update.get('next', '')}",
            observation=f"companies: {', '.join(tickers) or 'none'}; years: {years or 'none'}",
            tickers=tuple(tickers),
        )
    if node == "strategy":
        planned = [call_key(c["name"], c["args"]) for c in update.get("planned") or []]
        stop = update.get("retrieval_stop")
        return StepRecord(
            **step,
            thought=update.get("thinking", ""),
            action="plan: " + ("; ".join(planned) or "no calls"),
            observation=f"next: {update.get('next', '')}" + (f" ({stop})" if stop else ""),
        )
    if node == "execute":
        calls = []
        for record in update.get("attempts") or []:
            found = tuple(known[ref] for ref in record.get("refs", []) if ref in known)
            calls.append(ToolCallRecord(
                tool=record["tool"], args=record["args"],
                status="success" if record["ran"] else "cancelled",
                outcome=record["outcome"], evidence=found,
            ))
        lines = [f"{call_key(c.tool, c.args)} -> {c.outcome}" for c in calls]
        return StepRecord(
            **step,
            action=f"execute {len(calls)} call(s)",
            observation="\n".join(lines)[:OBSERVATION_CHARS],
            tool_calls=tuple(calls),
            tickers=_tickers(update.get("evidence") or []),
        )
    if node == "evaluate":
        stop = update.get("retrieval_stop")
        return StepRecord(
            **step,
            thought=update.get("feedback", ""),
            action=f"grade -> {update.get('next', '')}" + (f" ({stop})" if stop else ""),
            observation=(update.get("knowledge") or "")[:OBSERVATION_CHARS],
        )
    if node in ("answer", "decline"):
        answer = update.get("answer", "")
        cited = tuple(known[ref] for ref in cited_refs(answer, known))
        return StepRecord(
            **step,
            action=f"{node} -> {update.get('status', '')}",
            observation=answer[:OBSERVATION_CHARS],
            cited=cited,
            tickers=_tickers(cited),
        )
    return StepRecord(**step, action=node, observation=", ".join(sorted(update)))


def outcome_of_run(
    state: Mapping[str, Any], metrics: Mapping[str, float], *, interrupted: bool = False
) -> RunOutcome:
    """The trace's outcome: success only when answered; otherwise the honest status is the
    error kind (`partial`, `insufficient_evidence`, `out_of_scope`, or `awaiting_user` when the
    run stopped at an interrupt)."""
    status = "awaiting_user" if interrupted else state.get("status") or "unknown"
    return RunOutcome(
        success=status == "answered",
        summary=(state.get("answer") or status)[:500],
        error_kind=None if status == "answered" else status,
        metrics={"rounds": float(state.get("rounds", 0)),
                 "evidence": float(len(state.get("evidence", []))),
                 **{k: float(v) for k, v in metrics.items()}},
    )


def interrupt_text(value: Any) -> str:
    """What an `interrupt()` asked the user: its `question` when it passed a dict."""
    return str(value.get("question", value) if isinstance(value, Mapping) else value)


def run_traced(
    app,
    question: str,
    port: "MemoryPort",
    *,
    session_id: str,
    config: Mapping[str, Any] | None = None,
    resume: Any = None,
    messages: bool = True,
) -> TracedRun:
    """Run `app` on `question`, writing one trace step per node update; with `resume`, continue
    an interrupted run of the same session instead (a new trace). The session id is the
    checkpointer's `thread_id`, so the graph's thread, the conversation and the traces share one
    key. With `messages`, what the user said and what the agent answered or asked back are stored
    as conversation messages (the library extracts entities from them), and the trace is linked
    to the message that started it."""
    meter = CallMeter()
    config = dict(config or {})
    config["callbacks"] = [*config.get("callbacks", []), meter]
    config["configurable"] = {"thread_id": session_id, **config.get("configurable", {})}
    said = question if resume is None else str(resume)
    inputs = {"question": question} if resume is None else Command(resume=resume)
    trace_id = port.start_trace(session_id=session_id, task=question)
    known: dict[str, Evidence] = {}
    state: dict[str, Any] = {}
    asked_back = None
    last = time.perf_counter()
    for mode, chunk in app.stream(inputs, config, stream_mode=["updates", "values"]):
        if mode == "values":
            state = chunk
            continue
        for node, update in chunk.items():
            elapsed = int((time.perf_counter() - last) * 1000)  # the node's run, not our write
            if node == "__interrupt__":
                asked_back = interrupt_text(update[0].value)
                continue
            update = update or {}
            known |= {item.ref: item for item in update.get("evidence") or []}
            port.add_step(trace_id, describe(node, update, known=known, duration_ms=elapsed))
            last = time.perf_counter()
    outcome = outcome_of_run(state, meter.summary(), interrupted=asked_back is not None)
    port.complete_trace(trace_id, outcome)
    if messages:
        tickers: Sequence[str] = state.get("tickers") or []
        started = port.add_message(session_id=session_id, role="user", content=said,
                                   mentions=tickers)
        port.link_trace_to_message(trace_id, started)
        reply = asked_back if asked_back is not None else state.get("answer")
        if reply:
            port.add_message(session_id=session_id, role="assistant", content=reply,
                             mentions=tickers)
    return TracedRun(trace_id=trace_id, state=state, outcome=outcome, meter=meter)
