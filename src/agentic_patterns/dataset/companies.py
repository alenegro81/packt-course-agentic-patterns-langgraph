"""The companies and fiscal years the course dataset covers (ADR-0003).

Fixed years, never "the latest N", so the expected answers to the question set do not drift.
Years are named as each company names them (ADR-0005).
"""

import re
from dataclasses import dataclass
from typing import Literal

from agentic_patterns.edgar import KNOWN_CIKS
from agentic_patterns.edgar.cik import name_key


@dataclass(frozen=True)
class CourseCompany:
    ticker: str
    name: str
    cik: str
    group: Literal["learning", "held_out"]  # the Module 5 split


COMPANIES: tuple[CourseCompany, ...] = (
    CourseCompany("WMT", "Walmart", KNOWN_CIKS["wmt"], "learning"),
    CourseCompany("HD", "Home Depot", KNOWN_CIKS["hd"], "learning"),
    CourseCompany("TSLA", "Tesla", KNOWN_CIKS["tsla"], "learning"),
    CourseCompany("MSFT", "Microsoft", KNOWN_CIKS["msft"], "held_out"),
    CourseCompany("NVDA", "NVIDIA", KNOWN_CIKS["nvda"], "held_out"),
)

# Annual company facts (figures)
FACT_YEARS: tuple[int, ...] = tuple(range(2016, 2026))
# 10-K text
TEXT_YEARS: tuple[int, ...] = (2023, 2024, 2025)


def company_by_ticker(ticker: str) -> CourseCompany:
    for company in COMPANIES:
        if company.ticker == ticker.upper():
            return company
    raise KeyError(f"{ticker!r} is not a course company: {[c.ticker for c in COMPANIES]}")


def match_company(name: str) -> CourseCompany | None:
    """The course company `name` refers to, or None.

    Tolerant of how models write names ("Walmart Inc.", "wmt", "Home Depot (HD)",
    "Microsoft Corp. (MSFT)"): an exact name or ticker first, then the one course company the
    name mentions. A name that mentions two course companies matches neither."""
    key = name_key(name)
    for company in COMPANIES:
        if key in (name_key(company.name), company.ticker.lower()):
            return company
    mentioned = companies_mentioned(name)
    return mentioned[0] if len(mentioned) == 1 else None


def companies_mentioned(text: str) -> list[CourseCompany]:
    """The course companies `text` names, by name (any case) or by ticker (upper case only, so
    "hd" in a word or "the HD" in lower case does not count)."""
    words = f" {name_key(text)} "
    return [
        c
        for c in COMPANIES
        if f" {name_key(c.name)} " in words or re.search(rf"\b{c.ticker}\b", text)
    ]
