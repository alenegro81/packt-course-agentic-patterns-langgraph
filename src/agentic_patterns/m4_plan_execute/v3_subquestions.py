"""Module 4 v3: sub-questions, one Module 3 agent each, a joiner (SOURCE_MAP [S4.3], [S4.5]).

    START → plan ─fan_out─┬→ END                                (out of scope; an empty replan)
                          └→ sub_agent × N (Send) → join ─┬→ plan   (what is still missing)
                                                          └→ END    (the final answer)

The unit of the plan is a **sub-question**, not a step, and each one is answered by a whole
agent: Module 3's reflecting agent (Module 2b's strategy, execute and grader, then the answer,
Module 3's check and reviewer), compiled once and run once per sub-question, in parallel, with
LangGraph's `Send`. Each sub-question ends with its own honest status.

- **plan** decides first whether the question can be answered from the course data at all. It
  proposes the same scope fields as `common.analysis` (`companies`, `in_annual_report`) and
  `validate_plan` applies the same rule, so an out-of-scope question ends here, before any
  retrieval, and without the separate analysis call. Then it writes the sub-questions that can be
  asked now; a part that depends on another's answer (which 10-K to read) waits for the next
  round.
- **join** waits for every answer of the round, writes the curated `knowledge`, lists what is
  still missing, and decides: `answer` (it writes the final answer in the same call) or
  `replan` (back to the planner with what is missing). Python decides the move within a round
  budget and computes the final status from the sub-agents' statuses.

What v3 does not do: check the figures of the final answer. Each sub-answer passed Module 3's
check, but the joiner may compute a new one (a ratio, a comparison). Module 3's numeric guard over
the evidence of every sub-agent is the natural final checker (notebook §4.5).

Adapted from graphrag-benchmark `agent/advanced_question_answering/` (a sub-question graph
compiled once and invoked per sub-question) and `agent/sharadar_analyst/` (`validate_plan`); the
joiner follows LLMCompiler (Kim et al., 2023; the LangGraph tutorial's `JoinOutputs`: answer, or
replan with feedback). Changed: dependencies between sub-questions are not planned (no
`depends_on`, no waves): a later round asks what an earlier one made possible.
"""

import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END
from langgraph.types import Send
from pydantic import BaseModel, Field

from agentic_patterns.common.answers import COVERED, Coverage, out_of_scope_answer
from agentic_patterns.common.questions import Status
from agentic_patterns.common.tools import Evidence
from agentic_patterns.dataset.companies import FACT_YEARS, TEXT_YEARS, match_company

MAX_ROUNDS = 2  # one replan: enough for a question whose second part depends on its first
MAX_SUB_QUESTIONS = 4  # per round

DATA = (f"{COVERED}; reported figures for fiscal {FACT_YEARS[0]}-{FACT_YEARS[-1]}, 10-K text "
        f"for fiscal {TEXT_YEARS[0]}-{TEXT_YEARS[-1]}")


# ---------------------------------------------------------------------------
# Schemas and state
# ---------------------------------------------------------------------------


class LlmPlan(BaseModel):
    """The planner's proposal. Reasoning and scope first, the sub-questions last."""

    reasoning: str = Field(
        description="One or two sentences: what the question needs and how the sub-questions "
        "get it. On a later round: what is still missing and how the new sub-questions get it."
    )
    companies: list[str] = Field(
        description="The companies the question is about, each as its plain name only "
        "(e.g. 'Walmart'), including companies it only describes."
    )
    in_annual_report: bool = Field(
        description="True when the answer is the kind of information a company publishes in its "
        "annual report: its business, strategy, risk factors, results, figures, spending. False "
        "for investment advice, share-price predictions or general knowledge."
    )
    sub_questions: list[str] = Field(
        description="The sub-questions to ask now, each self-contained: it names the company, "
        "what to find and the fiscal years. Empty when the question cannot be answered from the "
        "annual reports."
    )


class SubQuestion(TypedDict):
    id: str  # s1, s2, ... across rounds: Python numbers them
    round: int
    question: str


class SubAnswer(TypedDict):
    id: str
    round: int
    question: str
    status: Status  # the sub-agent's own: answered | partial | insufficient_evidence | out_of_scope
    answer: str
    missing: list[str]
    evidence: list[Evidence]  # what the sub-agent found: for a final checker


class JoinDecision(BaseModel):
    """The joiner's judgement. Knowledge and gaps first, the decision last; flat, no `Union`."""

    knowledge: str = Field(
        description="Everything the answers establish that the question needs, each figure and "
        "statement with its reference in square brackets exactly as the answers give it. Carry "
        "forward the knowledge of earlier rounds."
    )
    missing: list[str] = Field(
        default_factory=list,
        description="What the question still needs that can be looked up, as information to find "
        "('the passage of Walmart's fiscal 2023 10-K that explains the decrease'). Empty when "
        "nothing more can be looked up.",
    )
    answer: str | None = Field(
        default=None, description="With `answer` only: the final answer, from the knowledge."
    )
    coverage: Coverage = Field(description="How much of the question the knowledge answers now.")
    decision: Literal["answer", "replan"]


class PlanExecuteState(TypedDict):
    question: str
    round: int
    planned: list[SubQuestion]  # this round's, after validate_plan: fan_out reads it
    plan_notes: Annotated[list[str], operator.add]  # validate_plan's corrections, every round
    sub_answers: Annotated[list[SubAnswer], operator.add]  # every round, in parallel
    knowledge: str  # the joiner's
    missing: list[str]  # the joiner's: the next round's brief
    answer: str
    status: str
    join_log: Annotated[list[str], operator.add]  # one line per join decision
    next: str


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------

PLANNER_PROMPT = f"""You plan how to answer ONE financial research question from the annual \
reports (Form 10-K) of the course companies. You do not answer it and you never state a figure. \
Each sub-question you write is answered by its own research agent, in parallel with the others; \
another step then answers the question from their answers.

The data: {DATA}.

First say what the question is about (`companies`, `in_annual_report`). If it is not something \
a company's annual report answers, return no sub-questions.

Otherwise write the sub-questions to ask now:
- Each is self-contained: it names the company, what to find and the fiscal years. Its agent \
sees nothing else.
- One sub-question per company and kind of evidence: one company's figures over several years \
are one sub-question (one tool call takes several years); what its 10-K says is another.
- Only what can be asked now. When which 10-K to read depends on a figure (the year with the \
lowest income, the year of a change), ask only for the figure in this round: do not ask for the \
text of every candidate year, and do not refer to a result you do not have ("the year \
identified as..."). After the answers come back you are asked again, with what they found.
- At most {{max_sub_questions}}. Never write a figure that is not in the question."""


def build_planner_prompt(max_sub_questions: int = MAX_SUB_QUESTIONS) -> str:
    return PLANNER_PROMPT.format(max_sub_questions=max_sub_questions)


def build_plan_message(state: Mapping[str, Any]) -> str:
    """Round 1: the question. A later round: also the knowledge, what is missing, and every
    sub-question already asked with its status (not asked again, except one retry of a
    sub-question that found nothing)."""
    message = f"Question: {state['question']}"
    if not state.get("sub_answers"):
        return message
    asked = "\n".join(f"- {a['id']} [{a['status']}]: {a['question']}" for a in state["sub_answers"])
    missing = "\n".join(f"- {m}" for m in state.get("missing") or []) or "(not listed)"
    return (f"{message}\n\nRound {state.get('round', 0) + 1}. What the research agents found so "
            f"far:\n{state.get('knowledge') or '(nothing)'}\n\nStill missing:\n{missing}\n\n"
            f"Already asked:\n{asked}\n\nWrite sub-questions only for what is still missing, "
            "using what was found (for example, the year to read). Do not ask again what was "
            "answered; a sub-question that ended insufficient_evidence may be asked once more, "
            "more precisely if you can.")


@dataclass
class PlanCheck:
    sub_questions: list[SubQuestion]
    notes: list[str] = field(default_factory=list)
    declined: str = ""  # why the question is out of scope; "" when it is not


def scope_problem(raw: LlmPlan) -> str:
    """Pure. `common.analysis`'s rule on the planner's scope fields: "" when in scope."""
    if others := [n for n in raw.companies if match_company(n) is None]:
        return f"names a company the course does not cover: {', '.join(others)}"
    if not raw.in_annual_report:
        return "not about what an annual report says"
    if not raw.companies:
        return "names no company"
    return ""


def retryable(sub_answers: Sequence[SubAnswer]) -> list[str]:
    """Pure. The sub-questions that may be asked once more: asked exactly once, and that once
    ended `insufficient_evidence` (the agent found nothing, or its answer failed the check). An
    answered, partial or declined sub-question is never asked again, nor one already retried."""
    asked: dict[str, list[str]] = {}
    for a in sub_answers:
        asked.setdefault(a["question"].strip().casefold(), []).append(a["status"])
    return [q for q, statuses in asked.items() if statuses == ["insufficient_evidence"]]


def validate_plan(raw: LlmPlan | None, question: str, *, asked: Sequence[str], round: int,
                  retry: Sequence[str] = (),
                  max_sub_questions: int = MAX_SUB_QUESTIONS) -> PlanCheck:
    """Pure. The model proposes, Python decides. Round 1: decline an out-of-scope question
    (`scope_problem`). Every round: drop empty sub-questions and those already asked (this round
    or an earlier one) unless `retry` allows one more try (`retryable`), keep at most
    `max_sub_questions`, and number them on from `asked`. An empty round-1 plan becomes one
    sub-question, the whole question (its agent's analysis decides); an empty later plan stays
    empty: there is nothing new to ask."""
    if round == 1 and raw is not None and (why := scope_problem(raw)):
        return PlanCheck([], [f"out of scope: {why}"], declined=why)
    notes, kept = [], []
    seen = {q.strip().casefold() for q in asked}
    retries = {q.strip().casefold() for q in retry}
    for text in (raw.sub_questions if raw else []):
        text = text.strip()
        key = text.casefold()
        if not text:
            notes.append("dropped an empty sub-question")
        elif key in retries:
            notes.append(f"retry of a sub-question that found nothing: {text!r}")
            retries.discard(key)
            seen.add(key)
            kept.append(text)
        elif key in seen:
            notes.append(f"dropped a sub-question already asked: {text!r}")
        else:
            seen.add(key)
            kept.append(text)
    if len(kept) > max_sub_questions:
        notes.append(f"kept {max_sub_questions} of {len(kept)} sub-questions")
        kept = kept[:max_sub_questions]
    if not kept and round == 1:
        notes.append("no sub-question: the whole question is one")
        kept = [question]
    first = len(asked) + 1
    subs = [SubQuestion(id=f"s{first + i}", round=round, question=text)
            for i, text in enumerate(kept)]
    return PlanCheck(subs, notes)


def stopped(why: str, knowledge: str, sub_answers: Sequence[SubAnswer]) -> dict:
    """Pure. An ending with no answer written: the knowledge as it stands, no model call.
    `partial` if any sub-question found something, else `insufficient_evidence`."""
    found = any(a["status"] in ("answered", "partial") for a in sub_answers)
    return {"answer": f"Stopped: {why}. What is known so far:\n{knowledge or '(nothing)'}",
            "status": "partial" if found else "insufficient_evidence"}


def plan(state: Mapping[str, Any], *, llm, system_prompt: str,
         max_sub_questions: int = MAX_SUB_QUESTIONS) -> dict:
    """Node: the planner proposes, `validate_plan` decides. Ends the run when round 1 is out of
    scope, or when a later round has nothing new to ask."""
    round_ = state.get("round", 0) + 1
    sub_answers = state.get("sub_answers") or []
    raw = llm.with_structured_output(LlmPlan).invoke(
        [SystemMessage(system_prompt), HumanMessage(build_plan_message(state))]
    )
    checked = validate_plan(raw, state["question"], asked=[a["question"] for a in sub_answers],
                            round=round_, retry=retryable(sub_answers),
                            max_sub_questions=max_sub_questions)
    update = {"round": round_, "planned": checked.sub_questions,
              "plan_notes": [f"round {round_}: {n}" for n in checked.notes]}
    if checked.declined:
        return update | {"answer": out_of_scope_answer(raw.companies), "status": "out_of_scope",
                         "next": "end"}
    if not checked.sub_questions:
        return update | stopped("nothing new to ask", state.get("knowledge", ""), sub_answers) | {
            "next": "end"}
    return update | {"next": "sub_agent"}


def fan_out(state: Mapping[str, Any]) -> list[Send] | str:
    """Pure router: one `Send` per planned sub-question, or END. LangGraph runs the sends in
    parallel and merges their `sub_answers` with the reducer before `join` runs."""
    if state["next"] == "end":
        return END
    return [Send("sub_agent", sub) for sub in state["planned"]]


# ---------------------------------------------------------------------------
# Sub-agent
# ---------------------------------------------------------------------------


def sub_agent(task: Mapping[str, Any], *, agent) -> dict:
    """Node, run once per `Send`: the compiled agent answers one sub-question from scratch (its
    own analysis, retrieval, answer, check and review). It never raises: a failed agent is an
    `insufficient_evidence` answer, and the sub-agents beside it carry on."""
    head = {"id": task["id"], "round": task["round"], "question": task["question"]}
    try:
        out = agent.invoke({"question": task["question"]})
    except Exception as exc:  # noqa: BLE001 - one failed sub-question must not end the run
        return {"sub_answers": [SubAnswer(**head, status="insufficient_evidence",
                                          answer=f"The agent failed: {exc}", missing=[],
                                          evidence=[])]}
    return {"sub_answers": [SubAnswer(
        **head, status=out.get("status") or "insufficient_evidence", answer=out.get("answer", ""),
        missing=list(out.get("missing") or []), evidence=list(out.get("evidence") or []),
    )]}


# ---------------------------------------------------------------------------
# Join
# ---------------------------------------------------------------------------

JOIN_PROMPT = f"""Research agents have each answered one sub-question of a financial research \
question. You collect their answers and decide whether the question can be answered now. You do \
not call tools.

The data: {DATA}.

First write `knowledge`: everything the answers establish that the question needs, each figure \
and passage with its reference in square brackets, exactly as the answers give it. Carry forward \
the knowledge of earlier rounds. Only what the answers say: no outside knowledge.

Then `missing`: what the question still needs that can be looked up, as information to find. \
What the data cannot have is not missing: a sub-question declined as out of scope, or a company \
or year outside the data above. Asking again finds nothing new: choose `answer` and say what the \
data does not cover. But an answer that found nothing for a year the data covers is worth a \
more precise sub-question.

Then choose one `decision`:
- `replan`: something missing can be looked up now, for example the 10-K of a year an answer \
has just found. Leave `answer` empty.
- `answer`: nothing more can be looked up. Write `answer` from the knowledge only: cite each \
figure and passage by its reference in square brackets, exactly as given, and name every part of \
the question it does not answer.

Set `coverage` in both cases: how much of the question the knowledge answers now."""


def build_join_message(state: Mapping[str, Any], *, last_round: bool) -> str:
    """The question, the knowledge of earlier rounds, and this round's answers with their
    statuses (earlier rounds' answers live on in the knowledge)."""
    this_round = [a for a in state["sub_answers"] if a["round"] == state["round"]]
    answers = "\n\n".join(f"{a['id']} [{a['status']}]: {a['question']}\n{a['answer']}"
                          for a in this_round)
    message = f"Question: {state['question']}\n\n"
    if state.get("knowledge"):
        message += f"Knowledge from earlier rounds:\n{state['knowledge']}\n\n"
    message += f"The answers of round {state['round']}:\n\n{answers}"
    if last_round:
        message += "\n\nThis is the last round: you must choose `answer`."
    return message


def final_status(coverage: Coverage, sub_answers: Sequence[SubAnswer]) -> Status:
    """Pure. The joiner proposes the coverage; Python decides the status. Every sub-question
    declined: out of scope. Nothing found, or no coverage: insufficient evidence. A full answer
    with a declined sub-question is partial at most."""
    statuses = {a["status"] for a in sub_answers}
    if statuses == {"out_of_scope"}:
        return "out_of_scope"
    if coverage == "none" or not statuses & {"answered", "partial"}:
        return "insufficient_evidence"
    return "answered" if coverage == "full" and "out_of_scope" not in statuses else "partial"


def next_after_join(decision: JoinDecision, *, round: int,
                    max_rounds: int = MAX_ROUNDS) -> tuple[Literal["plan", "end", "stop"], str]:
    """Pure. (next move, why). `end`: the joiner's answer stands; `plan`: another round;
    `stop`: end with the knowledge, no answer written and no further call."""
    if decision.decision == "answer":
        return ("end", "answered") if decision.answer else ("stop", "answer chosen, none written")
    if round < max_rounds:
        return "plan", f"replan: {len(decision.missing)} item(s) missing"
    return "stop", f"round budget spent ({max_rounds} rounds)"


def join(state: Mapping[str, Any], *, llm, system_prompt: str = JOIN_PROMPT,
         max_rounds: int = MAX_ROUNDS) -> dict:
    """Node: one call collects the round's answers, curates the knowledge and decides; Python
    enforces the round budget and decides the status."""
    round_ = state["round"]
    decision = llm.with_structured_output(JoinDecision).invoke([
        SystemMessage(system_prompt),
        HumanMessage(build_join_message(state, last_round=round_ >= max_rounds)),
    ])
    move, why = next_after_join(decision, round=round_, max_rounds=max_rounds)
    knowledge = decision.knowledge or state.get("knowledge", "")
    update = {"knowledge": knowledge, "missing": decision.missing,
              "join_log": [f"round {round_}: {decision.decision} -> {move}: {why}"]}
    if move == "plan":
        return update | {"next": "plan"}
    if move == "end":
        return update | {"answer": decision.answer, "next": "end",
                         "status": final_status(decision.coverage, state["sub_answers"])}
    return update | stopped(why, knowledge, state["sub_answers"]) | {"next": "end"}


def route(state: Mapping[str, Any]) -> str:
    """The router after `join`: reads the `next` it wrote. Typed as a plain mapping: LangGraph
    adds a router's TypedDict hint to the graph's channels."""
    return state["next"]
