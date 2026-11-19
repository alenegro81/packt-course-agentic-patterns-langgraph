"""Question analysis: which companies, fiscal years and figures a research question is about,
and whether the course data can answer it at all.

The model proposes (`QueryAnalysis`); Python decides (`analyse`). Out-of-scope questions are
declined here, before any retrieval. Moved from the Module 1 notebook (§1.4), where it is taught,
so that later modules start from the same analysis.
"""

from collections.abc import Mapping
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from agentic_patterns.dataset.companies import TEXT_YEARS, match_company


class QueryAnalysis(BaseModel):
    """What a research question needs from the annual reports."""

    reasoning: str = Field(
        description="One or two sentences: what the question asks, about which companies and "
        "which fiscal years."
    )
    companies: list[str] = Field(
        description="The companies the question is about, each as its plain name only "
        "(e.g. 'Walmart'), including companies it only describes."
    )
    fiscal_years: list[int] = Field(
        description="Every fiscal year the question asks about, as written ('fiscal 2024' -> "
        "2024; 'from 2023 to 2025' -> 2023, 2024, 2025); [] if it names none."
    )
    metrics: list[str] = Field(
        description="The reported figures the question asks for, in plain words "
        "(e.g. 'net income', 'capital expenditures'); [] if it asks for none."
    )
    search_query: str = Field(
        description="A short query to search the 10-K text for this question, without company "
        "names or years."
    )
    in_annual_report: bool = Field(
        description="True when the answer is the kind of information a company publishes in its "
        "annual report: its business, strategy, risk factors, results, figures, spending. False "
        "for investment advice, share-price predictions or general knowledge."
    )


ANALYSE_PROMPT = """You analyse research questions for a team of financial analysts.
The team answers questions from companies' annual reports (Form 10-K): their text and the figures
reported in them."""


def analyse(state: Mapping[str, Any], *, llm) -> dict:
    """Node: analyse `state["question"]`. Writes the analysis, the course companies it names
    (tickers), the fiscal years (the latest 10-K when it names none) and `next`: "retrieve", or
    "decline" when it is not about the annual reports or names a company the course does not
    cover."""
    analysis = llm.with_structured_output(QueryAnalysis).invoke(
        [SystemMessage(ANALYSE_PROMPT), HumanMessage(state["question"])]
    )
    matches = [match_company(name) for name in analysis.companies]
    in_scope = analysis.in_annual_report and bool(matches) and all(matches)
    return {
        "analysis": analysis,
        "tickers": list(dict.fromkeys(m.ticker for m in matches if m)),
        "fiscal_years": sorted(set(analysis.fiscal_years)) or [max(TEXT_YEARS)],
        "next": "retrieve" if in_scope else "decline",
    }
