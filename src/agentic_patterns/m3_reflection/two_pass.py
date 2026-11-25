"""One bounded reflection pass, no graph (SOURCE_MAP [S3.1]).

Call A lists the risks the passages state about a topic. Call B gets the same passages and A's
list and returns only what A missed. Python merges the two lists and enforces what both prompts
ask but a model does not always do: every risk must cite one of the passages shown. One extra
pass, not a loop: a loop needs a stopping rule of its own, and each round costs a call.

Adapted from packt-course-beyond-graphrag `extraction/entities.py` (`extract_entities`,
`_apply_reflection`, `_restrict_resolved_strings_to_settled_entities`) and `extraction/prompts.py`
(`REFLECTION_SYSTEM_PROMPT`): risks from 10-K passages instead of entities, and the backstop drops
an item with an unknown reference instead of resetting a field.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from agentic_patterns.common.retrieval import RetrievedChunk
from agentic_patterns.common.tools import render_item


class Risk(BaseModel):
    risk: str = Field(description="The risk in a few words, e.g. 'dependence on few suppliers'.")
    ref: str = Field(
        description="The reference of the passage that states it, exactly as given, without the "
        "square brackets."
    )


class RiskList(BaseModel):
    risks: list[Risk] = Field(default_factory=list)


LIST_PROMPT = """You list the risks a company names in the passages you are given, about the \
topic you are given. Only risks about that topic: leave out risks about other subjects, even \
when a passage mentions the topic in passing. One short item per distinct risk (two items that \
say the same thing are one item), each with the reference of the passage that states it. Only \
risks the passages state; no outside knowledge."""

MISSED_PROMPT = """You check a list of risks taken from the passages you are given, about the \
topic you are given. Read the passages again and return only the distinct risks about that \
topic that the list missed. A risk that the list already states in other words, or that is a \
consequence or a detail of a listed risk, is not missed: leave it out. Each with the reference \
of the passage that states it, chosen from the references in the passages. Return an empty list \
if nothing was missed: that is a good outcome, not a failure."""


def render_passages(passages: Sequence[RetrievedChunk]) -> str:
    return "\n\n".join(render_item(p) for p in passages)


def list_risks(topic: str, passages: Sequence[RetrievedChunk], *, llm) -> RiskList:
    """Call A."""
    return llm.with_structured_output(RiskList).invoke([
        SystemMessage(LIST_PROMPT),
        HumanMessage(f"Topic: {topic}\n\nPassages:\n{render_passages(passages)}"),
    ])


def missed_risks(
    topic: str, passages: Sequence[RetrievedChunk], first: RiskList, *, llm
) -> RiskList:
    """Call B: a different prompt, the same passages, and A's list; only the additions back."""
    listed = "\n".join(f"- {r.risk} [{r.ref}]" for r in first.risks) or "(none)"
    return llm.with_structured_output(RiskList).invoke([
        SystemMessage(MISSED_PROMPT),
        HumanMessage(
            f"Topic: {topic}\n\nPassages:\n{render_passages(passages)}\n\n"
            f"Risks already listed:\n{listed}"
        ),
    ])


def _key(text: str) -> str:
    return " ".join(text.casefold().split())


def merge_risks(first: Sequence[Risk], additions: Sequence[Risk]) -> list[Risk]:
    """A's list, then each addition whose wording is not already in it."""
    merged, seen = list(first), {_key(r.risk) for r in first}
    for risk in additions:
        if _key(risk.risk) not in seen:
            merged.append(risk)
            seen.add(_key(risk.risk))
    return merged


def keep_shown_refs(
    risks: Sequence[Risk], passages: Sequence[RetrievedChunk]
) -> tuple[list[Risk], list[Risk]]:
    """Backstop, on top of both prompts: (kept, dropped). A risk whose reference is not one of
    the passages shown is unsupported, whatever the prompt said, so it is dropped."""
    shown = {_key(p.ref) for p in passages}
    kept = [r for r in risks if _key(r.ref.strip("[] ")) in shown]
    return kept, [r for r in risks if r not in kept]


@dataclass(frozen=True)
class TwoPass:
    first: list[Risk]  # call A
    additions: list[Risk]  # call B
    kept: list[Risk]  # merged, then checked
    dropped: list[Risk]  # cited a passage that was not shown


def two_pass_risks(topic: str, passages: Sequence[RetrievedChunk], *, llm) -> TwoPass:
    """Two calls, merged in Python."""
    first = list_risks(topic, passages, llm=llm)
    additions = missed_risks(topic, passages, first, llm=llm)
    kept, dropped = keep_shown_refs(merge_risks(first.risks, additions.risks), passages)
    return TwoPass(first.risks, additions.risks, kept, dropped)
