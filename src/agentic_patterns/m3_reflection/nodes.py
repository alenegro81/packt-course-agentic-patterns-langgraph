"""The two nodes Module 3 adds to the 2b graph: `check` (the numeric guard, no model call) and
`review` (the reviewer, then `route_review`). Both decide and write `next`; the 2b router
`route` reads it. Budgets are keyword arguments bound with `functools.partial`.

Adapted from graphrag-benchmark `agent/sharadar_analyst/sharadar_analyst_nodes.py`
(`answer_node`, `reflect_node`) and MIR `agents/interrogation/graph.py` (`answer`).
"""

from langchain_core.messages import HumanMessage, SystemMessage

from agentic_patterns.m3_reflection.guard import check_draft, next_after_check
from agentic_patterns.m3_reflection.prompts import build_review_message
from agentic_patterns.m3_reflection.state import ReflectionState
from agentic_patterns.m3_reflection.verdict import ReviewVerdict, route_review


def check(
    state: ReflectionState, *, max_answer_retries: int = 1, max_retrieval_retries: int = 1
) -> dict:
    """Node, no model call: verify the draft's figures and references against the evidence. A
    problem goes back to the answer once, with the problem as feedback; then the run ends
    `insufficient_evidence`, because an unverifiable figure is worse than no answer."""
    status = state["status"]
    problem = check_draft(state["answer"], status, state.get("evidence", []), state["question"])
    answers = state.get("answer_retries", 0)
    next_node = next_after_check(
        problem,
        status,
        answers_left=max_answer_retries - answers,
        retrievals_left=max_retrieval_retries - state.get("retrieval_retries", 0),
    )
    if next_node == "answer":
        return {"answer_feedback": problem, "answer_retries": answers + 1, "next": "answer",
                "review_log": [f"check: {problem} -> retry the answer"]}
    if problem:
        return {"answer": f"The answer could not be verified: {problem}.",
                "status": "insufficient_evidence", "next": "end",
                "review_log": [f"check: {problem} -> no answer retry left, end"]}
    if next_node == "end":
        return {"next": "end", "review_log": ["check: insufficient, no retrieval retry left, end"]}
    return {"next": "review", "review_log": ["check: figures and references verified"]}


def review(
    state: ReflectionState,
    *,
    llm,
    system_prompt: str,
    max_answer_retries: int = 1,
    max_retrieval_retries: int = 1,
) -> dict:
    """Node: an independent reviewer proposes an action; `route_review` decides, within the
    budgets. A retrieval retry sends the reviewer's feedback to `strategy`; an answer retry to
    `answer`; otherwise the run ends with the status `route_review` sets."""
    retrievals, answers = state.get("retrieval_retries", 0), state.get("answer_retries", 0)
    left = {"retrievals_left": max_retrieval_retries - retrievals,
            "answers_left": max_answer_retries - answers}
    verdict = llm.with_structured_output(ReviewVerdict).invoke(
        [SystemMessage(system_prompt), HumanMessage(build_review_message(state, **left))]
    )
    routing = route_review(state["status"], state.get("missing", []), verdict, **left)
    out = {"verdict": verdict, "next": routing.next,
           "review_log": [f"review: {verdict.action} -> {routing.note}"]}
    if routing.next == "strategy":
        return out | {"feedback": routing.feedback, "answer_feedback": "",
                      "retrieval_retries": retrievals + 1}
    if routing.next == "answer":
        return out | {"answer_feedback": routing.feedback, "answer_retries": answers + 1}
    out |= {"status": routing.status, "covered": routing.covered, "missing": routing.missing}
    return out | ({"answer": routing.answer} if routing.answer is not None else {})
