"""The v3 executor: one bounded tool-calling loop per sub-question, run in parallel waves.

`run_sub_question` is the 2a loop written as a plain Python loop inside a function, with the same
guards (`screen_call`, `run_call`): it charges every model call to the shared `CallCounter`,
leaving `reserve` calls for the stages after it, and says why it stopped. `execute` (the node)
runs the pending sub-questions wave by wave, in a thread pool: a dependent sub-question sees what
its dependencies found; a retried one sees its earlier evidence and the reviewer's feedback.

The pool is LangChain's `ContextThreadPoolExecutor`: a plain `ThreadPoolExecutor` does not copy
context variables into its threads, so the run's config (callbacks such as `CallMeter`, tracing)
would not see the loops' model calls.

Adapted from graphrag-benchmark `agent/sharadar_analyst/sharadar_analyst_nodes.py`
(`run_sub_question`, `execute_node`); the attempt-log lines are Module 2b's.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables.config import ContextThreadPoolExecutor
from langchain_core.tools import BaseTool

from agentic_patterns.common.retrieval import ReportedFact
from agentic_patterns.common.tools import Evidence, ToolResult, render_item
from agentic_patterns.m2_react.extended.nodes import outcome_of
from agentic_patterns.m2_react.extended.state import CallRecord
from agentic_patterns.m2_react.loop import call_key, run_call, screen_call
from agentic_patterns.m4_plan_execute.v3_split.budget import (
    CallCounter,
    PlanBudget,
    downstream_reserve,
)
from agentic_patterns.m4_plan_execute.v3_split.plan import QuestionPlan, SubQuestion, waves
from agentic_patterns.m4_plan_execute.v3_split.prompts import (
    EXECUTOR_PROMPT,
    build_sub_question_message,
)


@dataclass
class SubQuestionResult:
    sub_question_id: str
    evidence: list[Evidence] = field(default_factory=list)  # new items, in the order found
    calls: list[CallRecord] = field(default_factory=list)
    summary: str = ""  # the loop's last reply: steers dependents, never reaches the answer
    rounds: int = 0  # model calls made
    stopped_because: str = "done"  # done | round_budget | llm_budget | error


def run_sub_question(
    sub: SubQuestion,
    *,
    llm,
    tools: Sequence[BaseTool],
    counter: CallCounter,
    reserve: int,
    budget: PlanBudget,
    prompt: str = EXECUTOR_PROMPT,
    context: str = "",
) -> SubQuestionResult:
    """The bounded loop for one sub-question. Never raises: a model failure ends this loop with
    `stopped_because="error"`, so the sub-questions running beside it carry on."""
    result = SubQuestionResult(sub.id)
    model = llm.bind_tools(tools)
    by_name = {t.name: t for t in tools}
    messages = [SystemMessage(prompt), HumanMessage(build_sub_question_message(sub, context))]
    seen: list[str] = []
    seen_refs: set[str] = set()
    for _ in range(budget.max_rounds_per_sub_question):
        if not counter.spend(reserve):
            result.stopped_because = "llm_budget"
            return result
        try:
            ai = model.invoke(messages)
        except Exception as exc:  # noqa: BLE001 — one failed loop must not stop its siblings
            result.stopped_because = "error"
            result.summary = f"Model error: {type(exc).__name__}: {exc}"[:300]
            return result
        result.rounds += 1
        messages.append(ai)
        if not ai.tool_calls:
            result.summary = ai.text.strip()
            return result
        for i, call in enumerate(ai.tool_calls):
            call = {**call, "id": call.get("id") or f"call_{result.rounds}_{i}"}
            name, args = call["name"], call["args"]
            reason = screen_call(name, args, index=i, seen=seen, known=by_name,
                                 max_calls_per_round=budget.max_calls_per_round)
            if reason:
                result.calls.append(CallRecord(tool=name, args=args, ran=False, new=0,
                                               outcome=reason, refs=[]))
                messages.append(ToolMessage(reason, tool_call_id=call["id"], name=name))
                continue
            seen.append(call_key(name, args))
            message = run_call(by_name[name], call)
            messages.append(message)
            found = message.artifact if isinstance(message.artifact, ToolResult) else None
            if found is None:  # the call failed: its message is the error
                result.calls.append(CallRecord(tool=name, args=args, ran=True, new=0,
                                               outcome=str(message.content)[:300], refs=[]))
                continue
            fresh = [item for item in found.items if item.ref not in seen_refs]
            seen_refs |= {item.ref for item in fresh}
            result.evidence += fresh
            result.calls.append(CallRecord(tool=name, args=args, ran=True, new=len(fresh),
                                           outcome=outcome_of(fresh, found.notes),
                                           refs=[i.ref for i in fresh]))
    result.stopped_because = "round_budget"
    return result


def context_for(
    sub: SubQuestion, results: Mapping[str, SubQuestionResult], feedback: str = ""
) -> str:
    """What a sub-question's loop sees besides its own text: the summaries and reported figures
    of the sub-questions it depends on; on a retry, what it already found and the reviewer's
    feedback."""
    parts = []
    for dep in sub.depends_on:
        found = results.get(dep)
        if found is None:
            continue
        figures = [render_item(item) for item in found.evidence if isinstance(item, ReportedFact)]
        block = found.summary or "(no summary)"
        if figures:
            block += "\n" + "\n".join(figures)
        parts.append(f"What {dep}, which this sub-question depends on, found:\n{block}")
    if (prior := results.get(sub.id)) and prior.evidence:
        refs = ", ".join(item.ref for item in prior.evidence)
        parts.append(f"Already found for this sub-question (do not fetch it again): {refs}")
    if feedback:
        parts.append(f"A reviewer asked for: {feedback}")
    return "\n\n".join(parts)


def merge_results(prior: SubQuestionResult | None, new: SubQuestionResult) -> SubQuestionResult:
    """A retried sub-question keeps what it had: earlier evidence and calls first."""
    if prior is None:
        return new
    known = {item.ref for item in prior.evidence}
    return SubQuestionResult(
        sub_question_id=new.sub_question_id,
        evidence=prior.evidence + [item for item in new.evidence if item.ref not in known],
        calls=prior.calls + new.calls,
        summary=new.summary or prior.summary,
        rounds=prior.rounds + new.rounds,
        stopped_because=new.stopped_because,
    )


def flatten(
    plan: QuestionPlan, results: Mapping[str, SubQuestionResult]
) -> tuple[list[Evidence], list[CallRecord]]:
    """Every item (once, even when two sub-questions found it) and every call, in plan order."""
    evidence: dict[str, Evidence] = {}
    attempts: list[CallRecord] = []
    for sub in plan.sub_questions:
        if found := results.get(sub.id):
            for item in found.evidence:
                evidence.setdefault(item.ref, item)
            attempts += found.calls
    return list(evidence.values()), attempts


def execute(
    state: Mapping,
    *,
    llm,
    tools: Sequence[BaseTool],
    counter: CallCounter,
    budget: PlanBudget,
    prompt: str = EXECUTOR_PROMPT,
) -> dict:
    """Node: run the pending sub-questions, wave by wave, up to `max_parallel` at a time. The
    loops may not spend the calls the stages after them need (`downstream_reserve`)."""
    plan: QuestionPlan = state["plan"]
    results = dict(state.get("results") or {})
    pending = set(state.get("pending") or [])
    todo = [s for s in plan.sub_questions if s.id in pending]
    answers_left = budget.max_answer_retries - state.get("answer_retries", 0)
    reserve = downstream_reserve(len(todo), answers_left)
    feedback = state.get("feedback", "")

    def run(sub: SubQuestion) -> SubQuestionResult:
        return run_sub_question(sub, llm=llm, tools=tools, counter=counter, reserve=reserve,
                                budget=budget, prompt=prompt,
                                context=context_for(sub, results, feedback))

    for wave in waves(todo):
        with ContextThreadPoolExecutor(max_workers=budget.max_parallel) as pool:
            outs = list(pool.map(run, wave))
        for sub, out in zip(wave, outs, strict=True):
            results[sub.id] = merge_results(results.get(sub.id), out)
    evidence, attempts = flatten(plan, results)
    return {
        "results": results,
        "fresh": [s.id for s in todo],
        "pending": [],
        "feedback": "",  # spent: the answer starts clean
        "evidence": evidence,
        "attempts": attempts,
        "next": "extract",
    }
