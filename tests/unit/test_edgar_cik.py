"""Unit tests for company name -> CIK resolution (edgar/cik.py).

Adapted from graphrag-benchmark `tests/test_edgar_cik.py`.
"""

import pytest

from agentic_patterns.edgar.cik import KNOWN_CIKS, CikResolver, name_key
from tests.unit.edgar_fakes import fixture_json, make_client

TICKERS_URL = "https://www.sec.gov/files/company_tickers_exchange.json"


def _resolver(tmp_path, overrides=None):
    routes = {TICKERS_URL: fixture_json("company_tickers_exchange.json")}
    client, session = make_client(routes, tmp_path)
    return CikResolver(client, overrides=overrides if overrides is not None else {}), session


class TestNameKey:
    @pytest.mark.parametrize(
        ("name", "key"),
        [
            ("Coca-Cola", "coca cola"),
            ("COCA COLA CO", "coca cola"),
            ("Johnson & Johnson", "johnson johnson"),
            ("The Home Depot, Inc.", "home depot"),
            ("NVIDIA Corporation", "nvidia"),
        ],
    )
    def test_normalises(self, name, key):
        assert name_key(name) == key


class TestResolve:
    def test_override_wins_without_network(self, tmp_path):
        resolver, session = _resolver(tmp_path, overrides={"Home Depot": "0000354950"})
        match = resolver.resolve("The Home Depot, Inc.")
        assert (match.cik, match.method) == ("354950", "override")
        assert session.calls == []

    @pytest.mark.parametrize(
        "company",
        ["Walmart", "WMT", "The Home Depot", "HD", "Tesla, Inc.", "TSLA", "Microsoft Corp",
         "MSFT", "NVIDIA", "NVDA"],
    )
    def test_every_course_company_has_an_override(self, company):
        assert name_key(company) in KNOWN_CIKS

    def test_ticker(self, tmp_path):
        resolver, _ = _resolver(tmp_path)
        match = resolver.resolve("AMD")
        assert (match.cik, match.method) == ("2488", "ticker")

    def test_exact_name(self, tmp_path):
        resolver, _ = _resolver(tmp_path)
        match = resolver.resolve("Coca-Cola Company")
        assert (match.cik, match.name, match.method) == ("21344", "COCA COLA CO", "exact")

    def test_fuzzy_name(self, tmp_path):
        resolver, _ = _resolver(tmp_path)
        match = resolver.resolve("Lockheed Martin Aerospace")
        assert (match.cik, match.method) == ("936468", "fuzzy")

    def test_legal_suffix_alone_is_not_a_match(self, tmp_path):
        resolver, _ = _resolver(tmp_path)
        with pytest.raises(ValueError, match="No EDGAR company matches"):
            resolver.resolve("XYZ Nonexistent Corp 99999")

    def test_ticker_file_loaded_once(self, tmp_path):
        resolver, session = _resolver(tmp_path)
        resolver.resolve("AMD")
        resolver.resolve("Walmart Inc")
        assert session.calls.count(TICKERS_URL) == 1
