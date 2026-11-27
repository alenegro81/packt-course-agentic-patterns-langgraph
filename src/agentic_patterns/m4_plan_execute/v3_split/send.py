"""The v3 fan-out with LangGraph's `Send` instead of a thread pool inside a node (D8).

    plan ──dispatch──> run_sub_question (one Send per ready sub-question) → collect ──dispatch──┐
      ^ "done" when nothing is pending <──────────────────────────────────────────────────────┘

`dispatch` is a pure router: it reads the state and returns one `Send` per pending sub-question
whose dependencies are done. Each branch runs `run_sub_question` on its own payload and returns
its result, which the `results` reducer merges; `collect` then marks the wave done, and
`dispatch` sends the next one. Each wave is a graph step you can see in a trace.

The trade-off: parallel branches see a snapshot of the state, so the shared model-call counter
cannot live there. It stays an object bound into the node, as in the in-node version, and the
reserve travels in each `Send` payload. The in-node `execute` keeps both in one place, which is
why it is the reference.
"""

import operator
from collections.abc import Mapping, Sequence
from typing import Annotated, Any, TypedDict

from langchain_core.tools import BaseTool
from langgraph.types import Send

from agentic_patterns.m4_plan_execute.v3_split.budget import (
    CallCounter,
    PlanBudget,
    downstream_reserve,
)
from agentic_patterns.m4_plan_execute.v3_split.execute import (
    SubQuestionResult,
    context_for,
    run_sub_question,
)
from agentic_patterns.m4_plan_execute.v3_split.plan import QuestionPlan, SubQuestion
from agentic_patterns.m4_plan_execute.v3_split.prompts import EXECUTOR_PROMPT


def merge_results(
    left: dict[str, SubQuestionResult], right: dict[str, SubQuestionResult]
) -> dict[str, SubQuestionResult]:
    """Reducer: parallel branches each return one result; all are kept."""
    return {**left, **right}


class SendState(TypedDict):
    question: str
    tickers: list[str]
    fiscal_years: list[int]
    plan: QuestionPlan
    plan_notes: list[str]
    pending: list[str]
    results: Annotated[dict[str, SubQuestionResult], merge_results]
    answer_retries: int
    waves: Annotated[list[list[str]], operator.add]  # the ids of each wave, in order
    next: str


class SubQuestionTask(TypedDict):
    """The payload of one Send: what one branch needs, and nothing else."""

    sub: SubQuestion
    context: str
    reserve: int


def ready(plan: QuestionPlan, pending: Sequence[str]) -> list[SubQuestion]:
    """Pure. The pending sub-questions whose dependencies are not pending (all of them, if a
    cycle left none ready)."""
    waiting = [s for s in plan.sub_questions if s.id in set(pending)]
    return [s for s in waiting if not set(s.depends_on) & set(pending)] or waiting


def dispatch(state: Mapping[str, Any], *, budget: PlanBudget) -> list[Send] | str:
    """Router: one Send per ready sub-question, or "done". It only reads the state."""
    if not state.get("pending"):
        return "done"
    plan: QuestionPlan = state["plan"]
    answers_left = budget.max_answer_retries - state.get("answer_retries", 0)
    # every sub-question of the plan may still need its extraction
    reserve = downstream_reserve(len(plan.sub_questions), answers_left)
    results = state.get("results") or {}
    return [
        Send("run_sub_question", SubQuestionTask(sub=sub, context=context_for(sub, results),
                                                 reserve=reserve))
        for sub in ready(plan, state["pending"])
    ]


def run_one(
    task: SubQuestionTask,
    *,
    llm,
    tools: Sequence[BaseTool],
    counter: CallCounter,
    budget: PlanBudget,
    prompt: str = EXECUTOR_PROMPT,
) -> dict:
    """Node (one per Send): the same loop as the in-node version, on its own payload."""
    sub = task["sub"]
    result = run_sub_question(sub, llm=llm, tools=tools, counter=counter,
                              reserve=task["reserve"], budget=budget, prompt=prompt,
                              context=task["context"])
    return {"results": {sub.id: result}}


def collect(state: Mapping[str, Any]) -> dict:
    """Node: the wave that just ran is done; what is still pending goes to the next one."""
    ran = [p for p in state["pending"] if p in state.get("results", {})]
    return {"pending": [p for p in state["pending"] if p not in ran], "waves": [ran]}
