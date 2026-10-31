import pytest

from agentic_patterns.dataset.companies import (
    COMPANIES,
    companies_mentioned,
    company_by_ticker,
    match_company,
)


def test_five_companies_split_three_learning_two_held_out():
    assert [c.ticker for c in COMPANIES] == ["WMT", "HD", "TSLA", "MSFT", "NVDA"]
    assert [c.ticker for c in COMPANIES if c.group == "held_out"] == ["MSFT", "NVDA"]


@pytest.mark.parametrize(
    ("name", "ticker"),
    [
        ("Walmart", "WMT"),
        ("Walmart Inc.", "WMT"),
        ("The Home Depot", "HD"),
        ("hd", "HD"),
        ("NVIDIA Corporation", "NVDA"),
        ("Home Depot (HD)", "HD"),  # as a model wrote it, narrow no-break space included
        ("Microsoft Corp. (MSFT)", "MSFT"),
        ("Apple", None),
        ("Alphabet Inc. (GOOGL)", None),
        ("Home", None),
        ("Walmart and Tesla", None),  # two companies: neither
    ],
)
def test_match_company(name, ticker):
    match = match_company(name)
    assert (match.ticker if match else None) == ticker


@pytest.mark.parametrize(
    ("text", "tickers"),
    [
        ("What are Walmart's main risk factors?", ["WMT"]),
        ("Compare home depot and Tesla capex", ["HD", "TSLA"]),
        ("How did MSFT and NVDA grow?", ["MSFT", "NVDA"]),
        ("How did Apple's revenue change?", []),
        ("What does a threshold mean?", []),  # 'hd' inside a word is not a ticker
        ("the largest home improvement retailer", []),
    ],
)
def test_companies_mentioned(text, tickers):
    assert [c.ticker for c in companies_mentioned(text)] == tickers


def test_company_by_ticker_rejects_others():
    assert company_by_ticker("tsla").name == "Tesla"
    with pytest.raises(KeyError):
        company_by_ticker("AAPL")
