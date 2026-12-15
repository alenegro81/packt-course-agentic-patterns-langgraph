"""Module 4 v2: the replanner as knowledge curator (SOURCE_MAP [S4.2]).

    plan_step → execute_step → replan_step ─┬→ execute_step   (continue: the next step of the plan)
         ^                                  ├→ plan_step      (replan: feedback for a new plan)
         └──────────────────────────────────┘└→ END           (an answer, or a budget stop)

What changes from v1: steps are structured (`action`, `description`, `reason`); the replanner
always rewrites a curated `knowledge` field, from the knowledge and the *last* step's result
only, and chooses one of three moves: answer, continue, or send feedback to the planner for a new
plan. It never edits the plan itself: on `continue` Python advances the cursor, as in v1. The
schema is flat (no `Union`: some providers' structured output rejects `oneOf`), with the decision
last; the prompts are written for full autonomy (no step may ask the user anything). The model
proposes the move; `next_after_replan` decides it, with a step budget and a replan budget the
source did not have, and the prompt offers only the moves that are open. The knowledge is
curated, not verified: v3 verifies each part.

Adapted from nlq `notebooks/alessandro/04_test_planner.ipynb` (`PlanStep`, `Act`,
`PLANNER_SYSTEM_PROMPT`, `AGENT_SYSTEM_PROMPT`, `REPLANNER_PROMPT_TEMPLATE`, the nodes and
`should_end`). Changed: the replanner sees the knowledge and the last step's result instead of
every raw result (the knowledge is what replaces them); a `decision` field and a cursor instead of
a rewritten list of remaining steps; `next_after_replan` adds the budgets and handles a reply
without the field its decision needs; the search-fallback ladder is rewritten for the course
tools.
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
    """The replanner's judgement. The knowledge first, the decision last."""

    knowledge: str = Field(
        description="Updated knowledge after evaluating the last step: every useful fact so far, "
        "each figure with its reference in square brackets. Preserve what is still useful and "
        "add the new findings."
    )
    answer: str | None = Field(
        default=None,
        description="With `answer` only: the final answer, from the knowledge.",
    )
    feedback: str | None = Field(
        default=None,
        description="With `replan` only: what failed (wrong tool, wrong input, a tool failure, "
        "the wrong company or year) and what a better plan should do.",
    )
    decision: Literal["answer", "continue", "replan"]


class CuratedState(TypedDict):
    question: str
    plan: list[PlanStep]
    cursor: int  # the index of the next step to run: Python advances it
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

REPLANNER_PROMPT = """You are a replanning assistant. You do not call tools and you do not edit \
the plan: you evaluate what the last executed step produced, keep the knowledge, and decide the \
next move. {autonomy}

You MUST always set `knowledge`: a complete, curated summary of everything known so far, with \
the latest result incorporated. Do not discard facts already established; keep each figure's \
reference in square brackets.

Then choose exactly ONE `decision`, from the moves open now (the message lists them):
- `answer`: the knowledge answers the objective, or nothing left to do can add what it needs. \
Write `answer` from the knowledge only: cite each figure and passage by its reference in square \
brackets, exactly as the knowledge gives it, and name any part of the objective it does not \
answer.
- `continue`: the plan is on track; its next step runs as written.
- `replan`: the last step shows the plan is fundamentally wrong (wrong tool, wrong input, tool \
failure, wrong company or year). Write `feedback`: what failed and what a better plan should do."""

MOVES = {
    "answer": "`answer`",
    "continue": "`continue` (next step: {next_step})",
    "replan": "`replan`",
}


def format_steps(steps: Sequence[PlanStep]) -> str:
    return "\n".join(f"{i}. [{s.action}] {s.description}" for i, s in enumerate(steps, 1))


def build_planner_prompt(tools: Sequence[BaseTool]) -> str:
    return PLANNER_PROMPT.format(
        autonomy=AUTONOMY, ladder=FALLBACK_LADDER, catalogue=tool_catalogue(tools)
    )


def plan_step(state: CuratedState, *, llm, system_prompt: str) -> dict:
    """Node: a plan, or a new plan that builds on the knowledge and answers the replanner's
    feedback; the cursor starts again at its first step. An empty plan becomes one step: the
    whole objective."""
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
    return {"plan": steps, "cursor": 0, "replan_feedback": "", "replans": replans}


def execute_step(state: CuratedState, *, agent) -> dict:
    """Node: the agent executes the step at the cursor, seeing the whole plan and the knowledge."""
    cursor = state["cursor"]
    step = state["plan"][cursor]
    task = (
        f"Full plan:\n{format_steps(state['plan'])}\n\n"
        f"Execute step {cursor + 1} only:\n  Action: {step.action}\n"
        f"  What to do: {step.description}\n  Why: {step.reason}"
    )
    if state.get("knowledge"):
        task += f"\n\nAccumulated knowledge:\n{state['knowledge']}"
    reply = agent.invoke({"messages": [HumanMessage(task)]})["messages"][-1]
    return {"past_steps": [(step.action, reply.text)], "cursor": cursor + 1,
            "steps_run": state.get("steps_run", 0) + 1}


Move = Literal["end", "plan", "execute", "stop"]


def open_moves(*, steps_left: int, steps_run: int, max_steps: int, replans: int,
               max_replans: int) -> list[str]:
    """Pure. The moves the budgets leave open: `answer` always; `continue` while steps remain and
    the step budget allows; `replan` while the replan budget allows."""
    moves = ["answer"]
    if steps_left > 0 and steps_run < max_steps:
        moves.append("continue")
    if replans < max_replans:
        moves.append("replan")
    return moves


def next_after_replan(
    act: Act, *, steps_left: int, steps_run: int, max_steps: int, replans: int, max_replans: int
) -> tuple[Move, str]:
    """Pure. (next move, why). The model proposes the decision, Python decides the move: a move
    the budgets have closed is refused, a refused replan carries on with the plan if it can, and
    "stop" ends the run with what is known (no answer written, or nothing left to do)."""
    open_ = open_moves(steps_left=steps_left, steps_run=steps_run, max_steps=max_steps,
                       replans=replans, max_replans=max_replans)
    if act.decision == "answer":
        return ("end", "answered") if act.answer else ("stop", "answer chosen, none written")
    if act.decision == "replan":
        if "replan" in open_:
            return "plan", "replan"
        if "continue" in open_:
            return "execute", f"replan budget spent ({max_replans}): continue with the plan"
        return "stop", f"replan budget spent ({max_replans} replan(s))"
    if "continue" in open_:
        return "execute", f"continue: {steps_left} step(s) left"
    if steps_left == 0:
        return "stop", "every step has run and the replanner did not answer"
    return "stop", f"step budget spent ({max_steps} steps)"


def build_replan_message(state: CuratedState, moves: Sequence[str]) -> str:
    plan, cursor = state["plan"], state["cursor"]
    action, result = state["past_steps"][-1]
    next_step = f"[{plan[cursor].action}] {plan[cursor].description}" if cursor < len(plan) else ""
    open_ = ", ".join(MOVES[m].format(next_step=next_step) for m in moves)
    return (
        f"Objective: {state['question']}\n\n"
        f"Current plan:\n{format_steps(plan)}\n\n"
        f"Steps done so far: {', '.join(a for a, _ in state['past_steps'])}\n\n"
        f"Last step: {action}\nIts result:\n{result}\n\n"
        f"Accumulated knowledge:\n{state.get('knowledge') or '(none yet)'}\n\n"
        f"Moves open now: {open_}."
    )


def replan_step(state: CuratedState, *, llm, max_steps: int = 6, max_replans: int = 1) -> dict:
    """Node: rewrite the knowledge, then answer, continue or replan, within the budgets. A stop
    is answered with the knowledge as it stands, without a model call."""
    budgets = {"steps_left": len(state["plan"]) - state["cursor"],
               "steps_run": state.get("steps_run", 0), "max_steps": max_steps,
               "replans": state.get("replans", 0), "max_replans": max_replans}
    act = llm.with_structured_output(Act).invoke([
        SystemMessage(REPLANNER_PROMPT.format(autonomy=AUTONOMY)),
        HumanMessage(build_replan_message(state, open_moves(**budgets))),
    ])
    move, why = next_after_replan(act, **budgets)
    update = {"knowledge": act.knowledge or state.get("knowledge", ""),
              "replan_log": [f"{act.decision} -> {move}: {why}"]}
    if move == "end":
        return update | {"response": act.answer, "next": END}
    if move == "plan":
        return update | {"replan_feedback": act.feedback or "(no reason given)",
                         "next": "plan_step"}
    if move == "execute":
        return update | {"next": "execute_step"}
    known = update["knowledge"] or "(nothing)"
    return update | {"response": f"Stopped: {why}. What is known so far:\n{known}", "next": END}


def route(state: CuratedState) -> str:
    """The one router: reads the `next` the replanner wrote."""
    return state["next"]
