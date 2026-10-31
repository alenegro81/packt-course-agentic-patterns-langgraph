"""Live EDGAR checks for agentic_patterns.edgar. Skipped unless EDGAR_USER_AGENT is set.

Run with:
    .venv/bin/pytest -m e2e tests/e2e/test_edgar_e2e.py

Adapted from graphrag-benchmark `tests/test_edgar_e2e.py`.
"""

from datetime import date

import pytest

from agentic_patterns.config import settings
from agentic_patterns.edgar import (
    KNOWN_CIKS,
    annual_facts,
    find_filing,
    get_cik_resolver,
    get_edgar_client,
    load_company_facts,
    load_submissions,
    parse_period,
)

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.skipif(not settings.edgar_user_agent, reason="EDGAR_USER_AGENT not configured"),
]

# The registered name each KNOWN_CIKS entry must point to (upper case, prefix match).
EXPECTED_NAMES = {
    "104169": "WALMART",
    "354950": "HOME DEPOT",
    "1318605": "TESLA",
    "789019": "MICROSOFT",
    "1045810": "NVIDIA",
}


@pytest.mark.parametrize("cik", sorted(set(KNOWN_CIKS.values())))
def test_known_ciks_point_to_the_course_companies(cik):
    submissions = load_submissions(get_edgar_client(), cik)
    assert submissions.name.upper().startswith(EXPECTED_NAMES[cik])
    assert submissions.fiscal_year_end is not None


def test_ticker_file_resolves_a_ticker():
    # Not in KNOWN_CIKS, so this goes through company_tickers_exchange.json.
    assert get_cik_resolver().resolve("AAPL").cik == "320193"


def test_52_53_week_10k_is_found_and_downloads():
    # Home Depot's year to 2025-02-02 is FY2025 under the course rule (the company: fiscal 2024).
    client = get_edgar_client()
    submissions = load_submissions(client, KNOWN_CIKS["home depot"])
    filing = find_filing(client, submissions, "10-K", parse_period("FY2025"))
    assert filing.report_date == date(2025, 2, 2)
    html = client.get_bytes(filing.url)
    assert b"<html" in html[:5000].lower() or b"<?xml" in html[:100].lower()


def test_company_facts_reachable():
    facts = load_company_facts(get_edgar_client(), KNOWN_CIKS["microsoft"])
    revenue = annual_facts(facts, "RevenueFromContractWithCustomerExcludingAssessedTax", [2025])
    assert revenue and revenue[0].end == date(2025, 6, 30)
