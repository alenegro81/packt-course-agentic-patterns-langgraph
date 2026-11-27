"""v3 knowledge extraction: per sub-question, atomic facts verified against the evidence they cite.

Python decides who needs a model call. A reported figure is already an atomic fact with a value
from the data, so it becomes a `KnownFact` with no call. A sub-question that found 10-K passages
gets one extraction call; each fact it proposes is kept only if its references exist among that
sub-question's evidence and every figure in it is stated there (`verify_fact`: verbatim, at the
precision written, no arithmetic). A fact that fails is dropped with its reason, never repaired.
The answer sees the verified facts only (`knowledge`), never the passages.

Adapted from MIR `agents/interrogation/synthesis.py` (`extract_knowledge`, `_accept_fact`), with
the course's readable references in place of MIR's `e3` handles, and Module 3's guard as the
number check.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from agentic_patterns.common.retrieval import ReportedFact, RetrievedChunk
from agentic_patterns.common.tools import Evidence
from agentic_patterns.m3_reflection.guard import cited_refs, resolve, unverified_figures
from agentic_patterns.m4_plan_execute.v3_split.budget import CallCounter
from agentic_patterns.m4_plan_execute.v3_split.plan import QuestionPlan, SubQuestion
from agentic_patterns.m4_plan_execute.v3_split.prompts import (
    EXTRACT_PROMPT,
    build_extract_message,
)


class LlmFact(BaseModel):
    statement: str = Field(
        description="One fact the sub-question needs, in one sentence, naming the company and "
        "fiscal year; any figure written exactly as the passage gives it."
    )
    refs: list[str] = Field(
        description="The references of the passages that state it, exactly as given."
    )


class ExtractedFacts(BaseModel):
    facts: list[LlmFact] = Field(default_factory=list)


class KnownFact(BaseModel):
    id: str  # "s1.f2"
    sub_question_id: str
    statement: str
    refs: list[str]


def fact_from_figure(item: ReportedFact) -> str:
    return (f"{item.ticker} FY{item.fiscal_year} {item.label}: {item.display_value()} "
            f"(period ended {item.period_end})")


def verify_fact(fact: LlmFact, evidence: Sequence[Evidence]) -> tuple[list[str], str]:
    """Pure. (the references it cites that exist in `evidence`, why it must be dropped or "").
    References it cites that do not exist are ignored; the figures are checked against the rest."""
    if not fact.statement.strip():
        return [], "empty statement"
    cited, _unknown = resolve(fact.refs, evidence)
    if not cited:
        return [], "cites no evidence of this sub-question"
    if bad := unverified_figures(fact.statement, cited, derived=False):
        return [], f"figures not stated in the cited evidence: {', '.join(bad)}"
    return [item.ref for item in cited], ""


def passages_to_read(
    chunks: Sequence[RetrievedChunk], summary: str, limit: int
) -> list[RetrievedChunk]:
    """The passages the loop's summary cites first, then the rest in the order found, up to
    `limit`."""
    cited = {ref.lower() for ref in cited_refs(summary)}
    first = [c for c in chunks if c.ref.lower() in cited]
    return (first + [c for c in chunks if c not in first])[:limit]


def render_knowledge(plan: QuestionPlan, facts: Sequence[KnownFact]) -> str:
    """The verified facts, by sub-question, each followed by its references in square brackets
    (the form the answer cites). A sub-question with none says so."""
    blocks = []
    for sub in plan.sub_questions:
        own = [f for f in facts if f.sub_question_id == sub.id]
        lines = [f"- {f.id}: {f.statement} [{'; '.join(f.refs)}]" for f in own]
        blocks.append(f"{sub.id}: {sub.text}\n" + ("\n".join(lines) or "- no verified facts"))
    return "\n\n".join(blocks)


def extract(state: Mapping[str, Any], *, llm, counter: CallCounter, max_passages: int = 20) -> dict:
    """Node: verified facts for the sub-questions the last execute pass ran. Figures need no
    call; passages get one extraction call per sub-question, run in parallel, each charged to
    the counter first."""
    plan: QuestionPlan = state["plan"]
    fresh = set(state.get("fresh") or [])
    results = state.get("results") or {}
    subs = [s for s in plan.sub_questions if s.id in fresh and s.id in results]

    found: dict[str, list[tuple[str, list[str]]]] = {s.id: [] for s in subs}  # (statement, refs)
    dropped: list[dict[str, Any]] = []
    log: list[str] = []
    asks: list[tuple[SubQuestion, list[RetrievedChunk]]] = []
    for sub in subs:
        evidence = results[sub.id].evidence
        found[sub.id] += [(fact_from_figure(item), [item.ref])
                          for item in evidence if isinstance(item, ReportedFact)]
        chunks = [item for item in evidence if isinstance(item, RetrievedChunk)]
        if not chunks:
            continue
        if counter.spend():
            asks.append((sub, passages_to_read(chunks, results[sub.id].summary, max_passages)))
        else:
            log.append(f"extract {sub.id}: call budget spent, its passages were not read")

    if asks:
        replies = llm.with_structured_output(ExtractedFacts).batch(
            [[SystemMessage(EXTRACT_PROMPT), HumanMessage(build_extract_message(sub, chunks))]
             for sub, chunks in asks],
            return_exceptions=True,
        )
        for (sub, chunks), reply in zip(asks, replies, strict=True):
            if isinstance(reply, Exception):
                log.append(f"extract {sub.id}: the call failed ({type(reply).__name__})")
                continue
            for fact in reply.facts:
                refs, why = verify_fact(fact, chunks)
                if why:
                    dropped.append({"sub_question": sub.id, "statement": fact.statement,
                                    "why": why})
                else:
                    found[sub.id].append((fact.statement.strip(), refs))

    new = [KnownFact(id=f"{sid}.f{n}", sub_question_id=sid, statement=statement, refs=refs)
           for sid, pairs in found.items() for n, (statement, refs) in enumerate(pairs, 1)]
    kept = [f for f in state.get("facts") or [] if f.sub_question_id not in fresh]
    order = {s.id: i for i, s in enumerate(plan.sub_questions)}
    facts = sorted(kept + new, key=lambda f: order[f.sub_question_id])
    old_drops = [d for d in state.get("dropped") or [] if d["sub_question"] not in fresh]
    return {
        "facts": facts,
        "dropped": old_drops + dropped,
        "knowledge": render_knowledge(plan, facts),
        "review_log": log,
        "next": "answer",
    }
