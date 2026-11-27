"""Module 4 v2: the replanner as knowledge curator (SOURCE_MAP [S4.2]).

    plan_step → execute_step → replan_step ─┬→ execute_step   (continue with the remaining steps)
         ^                                  ├→ plan_step      (replan_feedback: a full replan)
         └──────────────────────────────────┘└→ END           (a response, or a budget stop)

What changes from v1: steps are structured (`action`, `description`, `reason`); the replanner
always rewrites a curated `knowledge` field and chooses one of three moves in a flat schema (no
`Union`: some providers' structured output rejects `oneOf`); the prompts are written for full
autonomy (no step may ask the user anything). The model proposes the move; `next_after_replan`
decides it, with a step budget and a replan budget the source did not have. The knowledge is
curated, not verified: v3 adds the verification.

Adapted from nlq `notebooks/alessandro/04_test_planner.ipynb` (`PlanStep`, `Act`,
`PLANNER_SYSTEM_PROMPT`, `AGENT_SYSTEM_PROMPT`, `REPLANNER_PROMPT_TEMPLATE`, the nodes and
`should_end`). Changed: the replanner sees the knowledge and the last step's result instead of
every raw result (the knowledge is what replaces them); `next_after_replan` adds the budgets and
handles a reply that sets no move (the source crashed on an empty plan); the search-fallback
ladder is rewritten for the course tools.
"""

import operator
from collections.abc import Sequence
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END
from pydantic import BaseModel, Field

from agentic_patterns.common.tools import MODULE_4_STRATEGY_PROMPT, tool_catalogue


class PlanStep(BaseModel):
    action: str = Field(description="Short label for the step (e.g. 'get_wmt_net_income').")
    description: str = Field(
        description="Exactly what to do and which tool to call with which inputs."
    )
    reason: str = Field(
        description="Why this step is needed and what it contributes to answering the objective."
    )


class Plan(BaseModel):
    steps: list[PlanStep] = Field(description="Ordered list of structured steps to execute.")


# Flat: one optional field per move instead of a Union, which some providers reject as `oneOf`.
class Act(BaseModel):
    knowledge: str = Field(
        description="Updated knowledge after evaluating the last step: every useful fact so far, "
        "each figure with its reference in square brackets. Preserve what is still useful and "
        "add the new findings."
    )
    response: str | None = Field(
        default=None,
        description="The final answer, from the knowledge. Set only when the objective is fully "
        "answered.",
    )
    steps: list[PlanStep] | None = Field(
        default=None,
        description="The remaining steps, if the plan is progressing correctly. Only steps not "
        "yet executed.",
    )
    replan_feedback: str | None = Field(
        default=None,
        description="Set only if the plan is fundamentally wrong (wrong tool, wrong input, a "
        "tool failure, the wrong company or year): what failed and what a better plan should do.",
    )


class CuratedState(TypedDict):
    question: str
    plan: list[PlanStep]
    past_steps: Annotated[list[tuple[str, str]], operator.add]  # (action, the agent's reply)
    knowledge: str  # curated by the replanner
    response: str
    replan_feedback: str
    steps_run: int
    replans: int
    replan_log: Annotated[list[str], operator.add]  # one line per replanner decision
    next: str


AUTONOMY = """This is a fully autonomous pipeline: there is no human to answer questions. Never \
ask the user for clarification, confirmation or a choice, and never end with a question. If a \
search returns several candidates (concepts, sections), pick the best match yourself, say which \
one and why, and carry on."""

FALLBACK_LADDER = """Before concluding that the data has nothing: for a figure, try the other \
concept names find_concepts returns; for text, a semantic search first, then fulltext_search with \
the exact words, then read_section to read the whole Item."""

AGENT_PROMPT = f"""{MODULE_4_STRATEGY_PROMPT}

You execute a single step of a plan. {AUTONOMY}

{FALLBACK_LADDER}

Reply with what the step found, citing each figure and passage by its reference in square \
brackets, exactly as the tool gave it."""

PLANNER_PROMPT = """You are a planner. Break the objective into clear, targeted steps for an \
agent that can call the tools below. Keep the plan short: steps are tool calls and simple \
operations the agent can do.

{autonomy} Never include a step that asks the user anything or waits for confirmation.

{ladder}

For each step provide:
- action: a short label that identifies the step
- description: exactly what to do and which tool to call with which inputs (the tool's arguments \
and the outputs of earlier steps)
- reason: why the step is needed and what it contributes to answering the objective

The agent's tools:
{catalogue}"""

REPLANNER_PROMPT = """You are a replanning assistant. Evaluate whether the last executed step \
produced useful results and decide the next move. {autonomy}

Objective: {question}

Current plan:
{plan}

Steps done so far: {done}

Last step: {last_action}
Its result:
{last_result}

Accumulated knowledge:
{knowledge}

You MUST always set `knowledge`: a complete, curated summary of everything known so far, with \
the latest result incorporated. Do not discard facts already established; keep each figure's \
reference in square brackets.

Then choose exactly ONE of these, never more than one:
1. `response`: the knowledge already answers the objective completely.
2. `steps`: the plan is progressing correctly and steps remain. List only the steps not yet \
executed, with action, description and reason.
3. `replan_feedback`: the last step shows the plan is fundamentally wrong (wrong tool, wrong \
input, tool failure, wrong company or year). Explain what failed and what a better plan should \
do."""


def format_steps(steps: Sequence[PlanStep]) -> str:
    return "\n".join(f"{i}. [{s.action}] {s.description}" for i, s in enumerate(steps, 1))


def build_planner_prompt(tools: Sequence[BaseTool]) -> str:
    return PLANNER_PROMPT.format(
        autonomy=AUTONOMY, ladder=FALLBACK_LADDER, catalogue=tool_catalogue(tools)
    )


def plan_step(state: CuratedState, *, llm, system_prompt: str) -> dict:
    """Node: a plan, or a new plan that builds on the knowledge and answers the replanner's
    feedback. An empty plan becomes one step: the whole objective."""
    messages = [SystemMessage(system_prompt), HumanMessage(state["question"])]
    replans = state.get("replans", 0)
    if state.get("replan_feedback"):
        messages.append(HumanMessage(
            f"Knowledge so far:\n{state.get('knowledge') or '(none)'}\n\n"
            f"Why the previous plan failed:\n{state['replan_feedback']}\n\n"
            "Write a different plan that addresses this feedback and builds on the knowledge."
        ))
        replans += 1
    plan = llm.with_structured_output(Plan).invoke(messages)
    steps = plan.steps or [PlanStep(action="answer", description=state["question"],
                                    reason="the planner returned no steps")]
    return {"plan": steps, "replan_feedback": "", "replans": replans}


def execute_step(state: CuratedState, *, agent) -> dict:
    """Node: the agent executes step 1, seeing the whole plan and the knowledge."""
    step = state["plan"][0]
    task = (
        f"Full plan:\n{format_steps(state['plan'])}\n\n"
        f"Execute step 1 only:\n  Action: {step.action}\n  What to do: {step.description}\n"
        f"  Why: {step.reason}"
    )
    if state.get("knowledge"):
        task += f"\n\nAccumulated knowledge:\n{state['knowledge']}"
    reply = agent.invoke({"messages": [HumanMessage(task)]})["messages"][-1]
    return {"past_steps": [(step.action, reply.text)], "steps_run": state.get("steps_run", 0) + 1}


Move = Literal["end", "plan", "execute", "stop"]


def next_after_replan(
    act: Act, *, steps_run: int, max_steps: int, replans: int, max_replans: int
) -> tuple[Move, str]:
    """Pure. (next move, why). The model proposes, Python decides: `response` wins over
    `replan_feedback`, which wins over `steps` (with a note when the model set more than one);
    the step and replan budgets are enforced here. "stop" ends the run with what is known."""
    chosen = [name for name in ("response", "replan_feedback", "steps") if getattr(act, name)]
    extra = f" (the model set {' and '.join(chosen)}: {chosen[0]} taken)" if len(chosen) > 1 else ""
    if act.response:
        return "end", "answered" + extra
    if act.replan_feedback and replans < max_replans:
        return "plan", "full replan" + extra
    if act.steps and steps_run < max_steps:
        return "execute", f"continue: {len(act.steps)} step(s) left" + extra
    if act.steps:
        return "stop", f"step budget spent ({max_steps} steps)"
    if act.replan_feedback:
        return "stop", f"replan budget spent ({max_replans} replan(s))"
    return "stop", "the replanner chose no move"


def replan_step(state: CuratedState, *, llm, max_steps: int = 6, max_replans: int = 1) -> dict:
    """Node: rewrite the knowledge, then answer, continue or replan, within the budgets. A stop
    is answered with the knowledge as it stands, without a model call."""
    action, result = state["past_steps"][-1]
    act = llm.with_structured_output(Act).invoke([HumanMessage(REPLANNER_PROMPT.format(
        autonomy=AUTONOMY,
        question=state["question"],
        plan=format_steps(state["plan"]),
        done=", ".join(a for a, _ in state["past_steps"]),
        last_action=action,
        last_result=result,
        knowledge=state.get("knowledge") or "(none yet)",
    ))])
    move, why = next_after_replan(
        act, steps_run=state.get("steps_run", 0), max_steps=max_steps,
        replans=state.get("replans", 0), max_replans=max_replans,
    )
    update = {"knowledge": act.knowledge or state.get("knowledge", ""),
              "replan_log": [f"{move}: {why}"]}
    if move == "end":
        return update | {"response": act.response, "next": END}
    if move == "plan":
        return update | {"replan_feedback": act.replan_feedback, "next": "plan_step"}
    if move == "execute":
        return update | {"plan": act.steps, "next": "execute_step"}
    known = update["knowledge"] or "(nothing)"
    return update | {"response": f"Stopped: {why}. What is known so far:\n{known}", "next": END}


def route(state: CuratedState) -> str:
    """The one router: reads the `next` the replanner wrote."""
    return state["next"]
