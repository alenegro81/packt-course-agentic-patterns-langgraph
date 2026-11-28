"""The v3 nodes that call a model once each: `analyse`, `plan`, `answer`, `review`. Each charges
the call to the `CallCounter` first and ends honestly when it is refused. `execute` and `extract` have their
own modules; `check` is Module 3's node, unchanged.

    analyse ─┬→ decline
             └→ plan → execute → extract → answer → check ─┬→ answer
                          ^                                ├→ review ─┬→ execute (retry retrieval,
                          └────────────────────────────────┘          │   targeted)
                                                                      ├→ answer
                                                                      └→ END
Adapted from graphrag-benchmark `agent/sharadar_analyst/sharadar_analyst_nodes.py` (`plan_node`,
`answer_node`, `reflect_node`) and Module 3's `review`.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from agentic_patterns.common import analysis
from agentic_patterns.common.answers import GroundedAnswer, status_of
from agentic_patterns.m2_react.extended.prompts import ANSWER_PROMPT, build_answer_message
from agentic_patterns.m3_reflection.prompts import build_review_message
from agentic_patterns.m3_reflection.verdict import ReviewVerdict, route_review
from agentic_patterns.m4_plan_execute.v3_split.budget import (
    CallCounter,
    PlanBudget,
    downstream_reserve,
)
from agentic_patterns.m4_plan_execute.v3_split.extract import KnownFact
from agentic_patterns.m4_plan_execute.v3_split.plan import LlmPlan, QuestionPlan, validate_plan
from agentic_patterns.m4_plan_execute.v3_split.prompts import build_plan_message


def route(state: Mapping[str, Any]) -> str:
    """The one router: reads the `next` the last deciding node wrote. Typed as a plain mapping:
    LangGraph adds a router's TypedDict hint to the graph's channels, and Module 2's `route`
    (hinted `ExtendedState`) clashes with this state's `attempts`."""
    return state["next"]


def analyse(state: Mapping[str, Any], *, llm, counter: CallCounter) -> dict:
    """Node: `common.analysis.analyse`, charged to the counter like every other model call. It is
    the first call of the run, so the budget never refuses it."""
    counter.spend()
    return analysis.analyse(state, llm=llm)


def plan(state: Mapping[str, Any], *, llm, system_prompt: str, counter: CallCounter,
         budget: PlanBudget) -> dict:
    """Node: the planner proposes, `validate_plan` corrects. It runs once: there is no replanner.
    With the call budget refused, the fallback plan (the whole question) still runs."""
    raw: LlmPlan | None = None
    notes = []
    if counter.spend(reserve=downstream_reserve(0, budget.max_answer_retries)):
        raw = llm.with_structured_output(LlmPlan).invoke(
            [SystemMessage(system_prompt), HumanMessage(build_plan_message(state))]
        )
    else:
        notes.append("call budget spent before planning")
    question_plan, corrections = validate_plan(
        raw, state["question"], max_sub_questions=budget.max_sub_questions
    )
    return {
        "plan": question_plan,
        "plan_notes": notes + corrections,
        "pending": [s.id for s in question_plan.sub_questions],
        "results": {},
        "facts": [],
        "dropped": [],
        "feedback": "",
        "answer_retries": 0,
        "retrieval_retries": 0,
        "next": "execute",
    }


def without_facts(plan: QuestionPlan, facts: Sequence[KnownFact]) -> list[str]:
    """The sub-questions with no verified fact, as '<id>: <text>'."""
    covered = {f.sub_question_id for f in facts}
    return [f"{s.id}: {s.text}" for s in plan.sub_questions if s.id not in covered]


def answer(state: Mapping[str, Any], *, llm, counter: CallCounter) -> dict:
    """Node: answer from the verified facts only (Module 2b's prompt). The model proposes the
    coverage; Python decides the status, and a sub-question with no verified fact means partial
    at best."""
    missing = without_facts(state["plan"], state.get("facts") or [])
    if not state.get("facts"):
        return {"answer": "No verified facts were found for the question.",
                "status": "insufficient_evidence", "missing": missing}
    if not counter.spend():
        return {"answer": "The model-call budget was spent before the answer could be written.",
                "status": "insufficient_evidence", "missing": missing,
                "review_log": ["answer: call budget spent"]}
    result = llm.with_structured_output(GroundedAnswer).invoke(
        [SystemMessage(ANSWER_PROMPT), HumanMessage(build_answer_message(state, missing))]
    )
    return {"answer": result.answer, "status": status_of(result.coverage, missing),
            "missing": missing}


def retry_targets(plan: QuestionPlan, facts: Sequence[KnownFact]) -> list[str]:
    """Pure. Which sub-questions a retrieval retry re-runs: those with no verified fact; if
    every one has some, the gap is in what was found, so all of them."""
    covered = {f.sub_question_id for f in facts}
    return [s.id for s in plan.sub_questions if s.id not in covered] or [
        s.id for s in plan.sub_questions
    ]


def review(state: Mapping[str, Any], *, llm, system_prompt: str, counter: CallCounter,
           max_answer_retries: int = 1, max_retrieval_retries: int = 1) -> dict:
    """Node: Module 3's reviewer and `route_review`, with two changes: the call is charged to the
    counter (refused: the draft stands), and a retrieval retry goes back to `execute` for the
    sub-questions `retry_targets` picks."""
    retrievals, answers = state.get("retrieval_retries", 0), state.get("answer_retries", 0)
    left = {"retrievals_left": max_retrieval_retries - retrievals,
            "answers_left": max_answer_retries - answers}
    if not counter.spend():
        return {"next": "end", "review_log": ["review: call budget spent -> the draft stands"]}
    verdict = llm.with_structured_output(ReviewVerdict).invoke(
        [SystemMessage(system_prompt), HumanMessage(build_review_message(state, **left))]
    )
    routing = route_review(state["status"], state.get("missing", []), verdict, **left)
    out: dict[str, Any] = {"verdict": verdict,
                           "review_log": [f"review: {verdict.action} -> {routing.note}"]}
    if routing.next == "strategy":
        pending = retry_targets(state["plan"], state.get("facts") or [])
        return out | {"next": "execute", "pending": pending, "feedback": routing.feedback,
                      "answer_feedback": "", "retrieval_retries": retrievals + 1}
    if routing.next == "answer":
        return out | {"next": "answer", "answer_feedback": routing.feedback,
                      "answer_retries": answers + 1}
    out |= {"next": "end", "status": routing.status, "covered": routing.covered,
            "missing": routing.missing}
    return out | ({"answer": routing.answer} if routing.answer is not None else {})
