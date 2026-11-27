"""Module 4 v1: the tutorial plan-and-execute loop (SOURCE_MAP [S4.1]).

    plan_step → execute_step → replan_step ─┬→ execute_step   (the steps still to do)
                                            └→ END            (a response)

A planner writes free-text steps; a ReAct agent (`create_agent`, Module 2) executes step 1 only;
the replanner rereads every completed step and returns either the final response or the steps
still to do. Two weaknesses, on purpose: the steps are free text, and nothing distils what has
been learned (the replanner rereads every raw step result). Nothing caps the loop except the
run's `recursion_limit`, and nothing checks the replanner's output (a `Plan` with no steps
crashes `execute_step`). v2 changes all of these.

Adapted from nlq `notebooks/sara/Agent_with_dynamic_tools.ipynb` (the LangGraph plan-and-execute
tutorial): the same state, schemas and nodes, synchronous, `input` renamed `question`, the
Neo4j crime-data tools replaced by the course tools.
"""

import operator
from collections.abc import Sequence
from typing import Annotated, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END
from pydantic import BaseModel, Field


class PlanExecute(TypedDict):
    question: str
    plan: list[str]
    past_steps: Annotated[list[tuple[str, str]], operator.add]  # (step, the agent's reply)
    response: str


class Plan(BaseModel):
    steps: list[str] = Field(description="The steps to follow, in order.")


class Response(BaseModel):
    response: str


class Act(BaseModel):
    action: Response | Plan = Field(
        description="Use Response if you have enough information to answer. "
        "Use Plan if more tool calls are needed."
    )


PLANNER_PROMPT = """For the given objective, come up with a simple step-by-step plan. Each step \
is one task for an agent that has the tools below: say which tool to use and with what input. \
Do not add superfluous steps. The result of the final step should be the final answer.

Tools:
{tools}"""

REPLANNER_PROMPT = """For the given objective, come up with a simple step-by-step plan. Do not \
add superfluous steps. The result of the final step should be the final answer. Never ask the \
user for clarification.

Your objective was:
{question}

Your original plan was:
{plan}

You have currently done the following steps:
{past_steps}

Update your plan accordingly. If no more steps are needed and you can answer, respond with the \
answer. Otherwise, list only the steps that still need to be done; do not return steps already \
done."""


def tool_summary(tools: Sequence[BaseTool]) -> str:
    """One line per tool: its name and the first line of its docstring."""
    return "\n".join(f"- {t.name}: {t.description.splitlines()[0]}" for t in tools)


def numbered(steps: Sequence[str]) -> str:
    return "\n".join(f"{i}. {step}" for i, step in enumerate(steps, 1))


def plan_step(state: PlanExecute, *, llm, tools: Sequence[BaseTool]) -> dict:
    """Node: the first plan."""
    plan = llm.with_structured_output(Plan).invoke(
        [SystemMessage(PLANNER_PROMPT.format(tools=tool_summary(tools))),
         HumanMessage(state["question"])]
    )
    return {"plan": plan.steps}


def execute_step(state: PlanExecute, *, agent) -> dict:
    """Node: a ReAct agent executes step 1 of the plan, seeing the whole plan."""
    plan = state["plan"]
    task = f"For the following plan:\n{numbered(plan)}\n\nYou are tasked with executing step 1: {plan[0]}."
    reply = agent.invoke({"messages": [HumanMessage(task)]})["messages"][-1]
    return {"past_steps": [(plan[0], reply.text)]}


def replan_step(state: PlanExecute, *, llm) -> dict:
    """Node: the replanner sees every completed step, raw, and answers or replans."""
    done = "\n\n".join(f"Step: {step}\nResult: {result}" for step, result in state["past_steps"])
    act = llm.with_structured_output(Act).invoke([
        HumanMessage(REPLANNER_PROMPT.format(
            question=state["question"], plan=numbered(state["plan"]), past_steps=done
        ))
    ])
    if isinstance(act.action, Response):
        return {"response": act.action.response}
    return {"plan": act.action.steps}


def should_end(state: PlanExecute) -> str:
    return END if state.get("response") else "execute_step"
