"""The reviewer's verdict and the pure function that routes it.

The reviewer proposes an action; `route_review` decides, enforcing the retry budgets and
finalising honestly when a retry is refused. It is pure, so every case is a unit test.

Adapted from graphrag-benchmark `agent/sharadar_analyst/sharadar_analyst_schemas.py`
(`LlmReflection`, `ReflectionAction`) and MIR `agents/interrogation/synthesis.py`
(`route_reflection`, `Routing`): the verdict keeps MIR's flat coverage lists, the routing works
on the 2b state's `status` and `missing` instead of a draft object.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from agentic_patterns.common.questions import Status

ReviewAction = Literal["accept", "accept_partial", "retry_retrieval", "retry_answer", "give_up"]


class ReviewVerdict(BaseModel):
    """The reviewer's verdict on a draft. Reasoning fields first, decision last."""

    feedback: str = Field(
        description="What is wrong or missing. For retry_retrieval: which tool to call with "
        "which arguments; for retry_answer: what to fix in the answer. Empty when accepting."
    )
    covered: list[str] = Field(
        default_factory=list,
        description="Parts of the question the draft answers, as short labels such as "
        "'HD FY2024 capex'; no figures.",
    )
    missing: list[str] = Field(
        default_factory=list, description="Parts of the question the draft does not answer."
    )
    action: ReviewAction


@dataclass(frozen=True)
class Routing:
    """Where the review sends the run. `next == "end"`: finalise with `status` (and `answer`,
    when the draft is replaced); otherwise `feedback` goes to the retried node."""

    next: Literal["strategy", "answer", "end"]
    note: str  # why, in one line
    feedback: str = ""
    status: Status | None = None
    covered: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    answer: str | None = None


def gave_up(feedback: str) -> str:
    return "The question cannot be answered from the course data" + (
        f": {feedback}" if feedback else "."
    )


def route_review(
    status: Status,
    missing: Sequence[str],
    verdict: ReviewVerdict,
    *,
    retrievals_left: int,
    answers_left: int,
) -> Routing:
    """Pure. Retry budgets are enforced here, never by the model. `status` and `missing` are the
    draft's. When a retry is refused for budget, the draft is finalised honestly: a draft with a
    stated gap becomes partial; a draft the reviewer doubted with no stated gap stands (an
    unspecific doubt is not grounds to discard cited work); an insufficient draft stays
    insufficient."""
    empty = status == "insufficient_evidence"
    fb = verdict.feedback
    gap = list(verdict.missing or missing)

    def end(note: str, final: Status = status) -> Routing:
        return Routing("end", note, fb, final, list(verdict.covered), list(missing))

    def partial(note: str) -> Routing:
        return Routing("end", note, fb, "partial", list(verdict.covered), gap)

    def exhausted(what: str) -> Routing:
        if empty:
            return end(f"{what} exhausted; still insufficient")
        if gap:
            return partial(f"{what} exhausted; partial")
        return end(f"{what} exhausted; draft stands")

    action = verdict.action
    if action == "retry_retrieval":
        if retrievals_left > 0:
            return Routing("strategy", "retrying retrieval", fb)
        return exhausted("retrieval retries")
    if action == "retry_answer":
        if empty:  # nothing to fix in an answer that was never written
            return end("retry_answer on an insufficient draft; kept")
        if answers_left > 0:
            return Routing("answer", "retrying the answer", fb)
        return exhausted("answer retries")
    if action == "give_up":  # an insufficient draft already says why; a written one is replaced
        return Routing("end", "reviewer gave up", fb, "insufficient_evidence", [], gap,
                       None if empty else gave_up(fb))
    if empty:
        return end(f"{action} on an insufficient draft; kept")
    if action == "accept_partial":
        if not gap:
            return end("accept_partial with no stated gap; draft stands")
        return partial("accepted as partial")
    return end("accepted")
