"""The v3 plan: what the planner proposes (`LlmPlan`), what Python accepts (`QuestionPlan`), and
the order sub-questions run in (`waves`).

Python owns plan validity: `validate_plan` corrects every defect it can name and records a note
for each, so a bad plan degrades instead of failing. `waves` runs independent sub-questions
together and a dependent one after what it depends on.

Adapted from graphrag-benchmark `agent/sharadar_analyst/sharadar_analyst_schemas.py`
(`QuestionMode`, `SubQuestion`, `QuestionPlan`, `LlmPlan`) and `sharadar_analyst_nodes.py`
(`validate_plan`, `_acyclic`, `_waves`). Changed: no company in the plan (`common.analysis`
resolved it before planning), fiscal years as numbers, and `waves` cannot loop on a cycle.
"""

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, Field

QuestionMode = Literal["point_lookup", "multi_period", "multi_part"]


class LlmSubQuestion(BaseModel):
    id: str = Field(description="Short unique id: s1, s2, ...")
    text: str = Field(
        description="Self-contained sub-question: names the company, what to find and the "
        "fiscal years."
    )
    fiscal_years: list[int] = Field(
        default_factory=list, description="The fiscal years it is about, e.g. [2023, 2024]."
    )
    depends_on: list[str] = Field(
        default_factory=list,
        description="Ids of the sub-questions whose results it needs before it can start.",
    )


class LlmPlan(BaseModel):
    """The planner's proposal. Reasoning first, the plan last."""

    rationale: str = Field(description="One or two sentences on how the question will be answered.")
    mode: QuestionMode
    sub_questions: list[LlmSubQuestion]


class SubQuestion(BaseModel):
    id: str
    text: str
    fiscal_years: list[int] = Field(default_factory=list)
    depends_on: list[str] = Field(default_factory=list)


class QuestionPlan(BaseModel):
    mode: QuestionMode
    rationale: str
    sub_questions: list[SubQuestion] = Field(min_length=1)


def _acyclic(subs: Sequence[SubQuestion]) -> bool:
    done: set[str] = set()
    pending = list(subs)
    while pending:
        ready = [s for s in pending if set(s.depends_on) <= done]
        if not ready:
            return False
        done |= {s.id for s in ready}
        pending = [s for s in pending if s.id not in done]
    return True


def validate_plan(
    raw: LlmPlan | None, question: str, *, max_sub_questions: int
) -> tuple[QuestionPlan, list[str]]:
    """Python owns plan validity. Returns the corrected plan and a note for every correction:
    a missing or duplicate id renamed, an empty sub-question dropped, the plan truncated to the
    budget, dangling and self dependencies dropped, every dependency dropped on a cycle, and an
    empty plan (or no plan at all) replaced by one sub-question: the whole question."""
    notes: list[str] = []
    proposed = raw.sub_questions if raw else []
    taken = {s.id.strip() for s in proposed}

    def fresh_id() -> str:
        n = len(proposed) + 1
        while f"s{n}" in taken:
            n += 1
        taken.add(f"s{n}")
        return f"s{n}"

    subs: list[SubQuestion] = []
    seen: set[str] = set()
    for s in proposed:
        sid = s.id.strip()
        if not s.text.strip():
            notes.append(f"dropped {sid or 'a sub-question'}: no text")
            continue
        if not sid or sid in seen:
            new = fresh_id()
            notes.append(f"renamed {'a missing' if not sid else 'duplicate'} id {sid!r} to {new}")
            sid = new
        seen.add(sid)
        subs.append(SubQuestion(id=sid, text=s.text.strip(), fiscal_years=s.fiscal_years,
                                depends_on=list(dict.fromkeys(s.depends_on))))
    if len(subs) > max_sub_questions:
        notes.append(f"truncated {len(subs)} sub-questions to {max_sub_questions}")
        subs = subs[:max_sub_questions]
    ids = {s.id for s in subs}
    for s in subs:
        if dangling := [d for d in s.depends_on if d not in ids or d == s.id]:
            s.depends_on = [d for d in s.depends_on if d not in dangling]
            notes.append(f"dropped dependencies {dangling} of {s.id}: no such sub-question")
    if not _acyclic(subs):
        for s in subs:
            s.depends_on = []
        notes.append("dependency cycle: every dependency dropped")
    if not subs:
        notes.append("no usable sub-question: the whole question is one sub-question")
        return QuestionPlan(mode="point_lookup", rationale="fallback plan",
                            sub_questions=[SubQuestion(id="s1", text=question)]), notes
    return QuestionPlan(mode=raw.mode, rationale=raw.rationale, sub_questions=subs), notes


def waves(subs: Sequence[SubQuestion]) -> list[list[SubQuestion]]:
    """Independent sub-questions first; a dependent one runs after its dependencies. A
    dependency outside `subs` counts as done (a retry re-runs a subset). If nothing is ready
    (a cycle, which `validate_plan` removes) the rest runs as one last wave."""
    ids = {s.id for s in subs}
    done: set[str] = set()
    out, pending = [], list(subs)
    while pending:
        ready = [s for s in pending if {d for d in s.depends_on if d in ids} <= done] or pending
        out.append(ready)
        done |= {s.id for s in ready}
        pending = [s for s in pending if s.id not in done]
    return out
