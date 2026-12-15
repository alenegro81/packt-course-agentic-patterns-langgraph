"""Module 4 v1: plan once, execute one step at a time, check progress (SOURCE_MAP [S4.1]).

    plan_step → execute_step → check_step ─┬→ execute_step   (continue: the next step of the plan)
                                           └→ END            (an answer)

Three calls with three jobs. The planner writes free-text steps, once. A ReAct agent
(`create_agent`, Module 2) executes the step at `cursor`, seeing the plan and the results so far.
The checker judges the progress: answer now, or continue. It never changes the plan: Python
advances the cursor, and the plan's length bounds the run. After the last step the checker is
told it must answer.

What v1 cannot do, on purpose: change course when a step fails (it can only carry on or answer),
or distil what it has learned (the checker and the executor reread every raw result). v2 adds
both.

Adapted from the LangGraph plan-and-execute tutorial (via nlq
`notebooks/sara/Agent_with_dynamic_tools.ipynb`): the state, the planner prompt and the executor's
task. Changed: the tutorial's replanner is the planner's prompt plus the steps done, and returns
`Union[Response, Plan]` (the plan advances only because the model drops the step it has done).
Here a checker with its own prompt returns a flat decision, and a cursor in the state advances
the plan.
"""

import operator
from collections.abc import Sequence
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END
from pydantic import BaseModel, Field


class PlanExecute(TypedDict):
    question: str
    plan: list[str]  # written once
    cursor: int  # the index of the next step to run: Python advances it
    past_steps: Annotated[list[tuple[str, str]], operator.add]  # (step, the agent's reply)
    response: str
    check_log: Annotated[list[str], operator.add]  # one line per check
    next: str


class Plan(BaseModel):
    steps: list[str] = Field(description="The steps to follow, in order.")


class Check(BaseModel):
    """The checker's judgement. Reasoning first, the decision last; flat, no `Union`."""

    reasoning: str = Field(
        description="One or two sentences: what the results so far establish, and what the "
        "objective still needs."
    )
    answer: str | None = Field(
        default=None,
        description="With `answer` only: the final answer, from the results.",
    )
    decision: Literal["continue", "answer"]


PLANNER_PROMPT = """For the given objective, come up with a simple step-by-step plan. Each step \
is one task for an agent that has the tools below: say which tool to use and with what input. \
Do not add superfluous steps. The result of the final step should be the final answer.

Tools:
{tools}"""

CHECKER_PROMPT = """You check the progress of a plan that an agent is executing for an \
objective. You do not change the plan and you do not call tools: you decide whether the results \
so far answer the objective.

Choose one decision:
- `answer`: the results answer the objective, or the steps still to do cannot add anything it \
needs. Write `answer` from the results only: cite each figure and passage by its reference in \
square brackets, exactly as the results give it, and name any part of the objective they do not \
answer.
- `continue`: the objective needs the next step of the plan. Leave `answer` empty."""


def tool_summary(tools: Sequence[BaseTool]) -> str:
    """One line per tool: its name and the first line of its docstring."""
    return "\n".join(f"- {t.name}: {t.description.splitlines()[0]}" for t in tools)


def numbered(steps: Sequence[str]) -> str:
    return "\n".join(f"{i}. {step}" for i, step in enumerate(steps, 1))


def results_so_far(past_steps: Sequence[tuple[str, str]]) -> str:
    return "\n\n".join(f"Step: {step}\nResult: {result}" for step, result in past_steps)


def plan_step(state: PlanExecute, *, llm, tools: Sequence[BaseTool]) -> dict:
    """Node: the plan, once. An empty plan becomes one step: the whole objective."""
    plan = llm.with_structured_output(Plan).invoke(
        [SystemMessage(PLANNER_PROMPT.format(tools=tool_summary(tools))),
         HumanMessage(state["question"])]
    )
    return {"plan": plan.steps or [state["question"]], "cursor": 0}


def execute_step(state: PlanExecute, *, agent) -> dict:
    """Node: a ReAct agent executes the step at the cursor, seeing the plan and what the steps
    before it found (a later step may need an earlier result: the year to read)."""
    plan, cursor = state["plan"], state["cursor"]
    task = (f"For the following plan:\n{numbered(plan)}\n\n"
            f"You are tasked with executing step {cursor + 1}: {plan[cursor]}")
    if state.get("past_steps"):
        task += f"\n\nWhat the steps before it found:\n{results_so_far(state['past_steps'])}"
    reply = agent.invoke({"messages": [HumanMessage(task)]})["messages"][-1]
    return {"past_steps": [(plan[cursor], reply.text)], "cursor": cursor + 1}


def build_check_message(state: PlanExecute) -> str:
    plan, cursor = state["plan"], state["cursor"]
    left = (f"Next step: {plan[cursor]}" if cursor < len(plan)
            else "Every step of the plan has run: you must choose `answer`.")
    return (f"Objective: {state['question']}\n\nPlan:\n{numbered(plan)}\n\n"
            f"Steps done and their results:\n{results_so_far(state['past_steps'])}\n\n{left}")


def next_after_check(
    check: Check, *, cursor: int, n_steps: int
) -> tuple[Literal["execute", "end"], str]:
    """Pure. (next move, why). The checker proposes; the cursor decides whether there is a step
    to continue with."""
    if check.decision == "answer":
        return "end", "answered" if check.answer else "answer chosen, none written"
    if cursor < n_steps:
        return "execute", f"continue with step {cursor + 1} of {n_steps}"
    return "end", "every step has run and the checker did not answer"


def check_step(state: PlanExecute, *, llm) -> dict:
    """Node: one call judges the progress. Without an answer the run ends with the raw results,
    and no further call."""
    check = llm.with_structured_output(Check).invoke(
        [SystemMessage(CHECKER_PROMPT), HumanMessage(build_check_message(state))]
    )
    move, why = next_after_check(check, cursor=state["cursor"], n_steps=len(state["plan"]))
    update = {"check_log": [f"{move}: {why}"]}
    if move == "execute":
        return update | {"next": "execute_step"}
    results = results_so_far(state["past_steps"])
    response = check.answer or f"No answer ({why}). The results:\n{results}"
    return update | {"response": response, "next": END}


def route(state: PlanExecute) -> str:
    """The one router: reads the `next` the checker wrote."""
    return state["next"]
