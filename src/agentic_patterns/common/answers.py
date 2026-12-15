"""Honest endings shared by every module: the grounded-answer schema, the status rule, and the
two answers that need no model call (declined, insufficient evidence).

Moved from the Module 1 notebook (§1.4), where they are taught.
"""

from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, Field

from agentic_patterns.common.questions import Status
from agentic_patterns.dataset.companies import COMPANIES, match_company

COVERED = ", ".join(c.name for c in COMPANIES)

Coverage = Literal["full", "partial", "none"]


class GroundedAnswer(BaseModel):
    answer: str = Field(
        description="The answer, citing each source it uses by its label in square brackets, "
        "exactly as given. Name any part of the question the sources do not answer."
    )
    coverage: Coverage = Field(description="How much of the question the sources answer.")


def status_of(coverage: Coverage, missing: Sequence[str]) -> Status:
    """The model proposes `coverage`; Python decides the status. `missing`: the companies the
    question names for which no evidence was found."""
    if coverage == "none":
        return "insufficient_evidence"
    return "answered" if coverage == "full" and not missing else "partial"


def insufficient_message(tickers: Sequence[str], fiscal_years: Sequence[int]) -> str:
    years = ", ".join(f"FY{y}" for y in fiscal_years)
    return (
        f"No 10-K text or reported figures for {', '.join(tickers)} ({years}) in the course "
        "dataset (figures FY2016–FY2025, 10-K text FY2023–FY2025)."
    )


def out_of_scope_answer(companies: Sequence[str]) -> str:
    """The refusal, naming the companies among `companies` the course does not cover."""
    others = [n for n in companies if match_company(n) is None]
    reason = f" ({', '.join(others)} is not covered)" if others else ""
    return f"I can only answer questions about {COVERED}, from their SEC filings{reason}."


def decline(state: Mapping[str, Any]) -> dict:
    """Node: no model call. Reads the analysis (`common.analysis`) to name the companies the
    course does not cover. An honest refusal is a valid result, not an error."""
    analysis = state.get("analysis")
    return {
        "status": "out_of_scope",
        "answer": out_of_scope_answer(analysis.companies if analysis else []),
    }
