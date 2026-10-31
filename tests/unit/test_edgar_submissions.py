"""Unit tests for filing lookup (edgar/submissions.py) on recorded fixtures.

Adapted from graphrag-benchmark `tests/test_edgar_submissions.py`.
"""

from datetime import date

import pytest

from agentic_patterns.edgar.submissions import (
    FilingNotFoundError,
    FilingPeriod,
    filing_document_url,
    find_filing,
    fiscal_year_end_date,
    fiscal_year_of,
    iter_filings,
    load_submissions,
    normalize_cik,
    pad_cik,
    parse_period,
)
from tests.unit.edgar_fakes import make_client, submissions_routes

WALMART_PAGE = "https://data.sec.gov/submissions/CIK0000104169-submissions-001.json"


def _lookup(prefix, cik, form, period, tmp_path):
    client, session = make_client(submissions_routes(prefix), tmp_path)
    submissions = load_submissions(client, cik)
    return find_filing(client, submissions, form, parse_period(period)), session


class TestParsePeriod:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("FY2022", FilingPeriod(fiscal_year=2022)),
            ("fy2022", FilingPeriod(fiscal_year=2022)),
            (" 2022 ", FilingPeriod(fiscal_year=2022)),
            ("Q2 2023", FilingPeriod(fiscal_year=2023, quarter=2)),
            ("2023Q2", FilingPeriod(fiscal_year=2023, quarter=2)),
            ("2022-07-01", FilingPeriod(exact_date=date(2022, 7, 1))),
        ],
    )
    def test_valid(self, text, expected):
        assert parse_period(text) == expected

    @pytest.mark.parametrize("bad", ["FY22", "Q5 2023", "2022/12/31", "", "last year"])
    def test_invalid(self, bad):
        with pytest.raises(ValueError):
            parse_period(bad)

    def test_nominal_end(self):
        assert parse_period("FY2022").nominal_end() == date(2022, 12, 31)
        assert parse_period("Q1 2023").nominal_end() == date(2023, 3, 31)


class TestFiscalCalendar:
    @pytest.mark.parametrize(
        ("period_end", "fy"),
        [
            (date(2018, 1, 31), 2018),  # Walmart names its year after the end year
            (date(2023, 1, 1), 2022),  # J&J 52/53-week year ending in early January
            (date(2022, 1, 2), 2021),
            (date(2023, 12, 31), 2023),
            (date(2024, 2, 3), 2024),  # Best Buy's 53-week FY2024
            (date(2025, 2, 2), 2025),  # Home Depot's year to Feb 2 (it calls it fiscal 2024)
            (date(2025, 6, 30), 2025),  # Microsoft
        ],
    )
    def test_fiscal_year_of(self, period_end, fy):
        assert fiscal_year_of(period_end) == fy

    def test_fiscal_year_end_date(self):
        assert fiscal_year_end_date(2023, "0630") == date(2023, 6, 30)
        assert fiscal_year_end_date(2022, "0103") == date(2023, 1, 3)
        assert fiscal_year_end_date(2024, "0229") == date(2024, 2, 29)
        assert fiscal_year_end_date(2023, "0229") == date(2023, 2, 28)
        assert fiscal_year_end_date(2023, None) == date(2023, 12, 31)


class TestIdentifiers:
    def test_cik_forms(self):
        assert normalize_cik("CIK0000320193") == "320193"
        assert normalize_cik(320193) == "320193"
        assert pad_cik("320193") == "0000320193"
        with pytest.raises(ValueError):
            normalize_cik("AAPL")

    def test_document_url(self):
        assert filing_document_url("0000104169", "0000104169-18-000028", "a.htm") == (
            "https://www.sec.gov/Archives/edgar/data/104169/000010416918000028/a.htm"
        )


class TestPagination:
    def test_iterates_recent_then_older_pages(self, tmp_path):
        client, session = make_client(submissions_routes("walmart"), tmp_path)
        filings = list(iter_filings(client, load_submissions(client, "104169")))
        years = [f.report_date.year for f in filings]
        assert years == [2024, 2023, 2022, 2021, 2020, 2019, 2018, 2017, 2016]
        assert session.calls[-1] == WALMART_PAGE

    def test_older_page_not_fetched_when_recent_suffices(self, tmp_path):
        filing, session = _lookup("walmart", "104169", "10-K", "FY2022", tmp_path)
        assert filing.accession_number == "0000104169-22-000012"
        assert WALMART_PAGE not in session.calls

    def test_filing_only_in_older_page_is_found(self, tmp_path):
        filing, session = _lookup("walmart", "104169", "10-K", "FY2018", tmp_path)
        assert filing.accession_number == "0000104169-18-000028"
        assert filing.report_date == date(2018, 1, 31)
        assert filing.url.endswith("/104169/000010416918000028/wmtform10-kx1312018.htm")
        assert WALMART_PAGE in session.calls


class TestFindFiling:
    def test_early_january_year_end_maps_to_previous_fiscal_year(self, tmp_path):
        filing, _ = _lookup("jnj", "200406", "10-K", "FY2022", tmp_path)
        assert filing.report_date == date(2023, 1, 1)

    def test_fiscal_quarter_uses_company_calendar(self, tmp_path):
        # Best Buy: fiscal year ends ~Jan 30, so Q2 FY2024 ends Jul 29, 2023.
        filing, _ = _lookup("bestbuy", "764478", "10-Q", "Q2 2024", tmp_path)
        assert filing.accession_number == "0000764478-23-000041"

    def test_fiscal_quarter_for_june_year_end(self, tmp_path):
        # Amcor: fiscal year ends Jun 30, so Q2 FY2023 ends Dec 31, 2022.
        filing, _ = _lookup("amcor", "1748790", "10-Q", "2023Q2", tmp_path)
        assert filing.report_date == date(2022, 12, 31)

    def test_8k_matches_on_filing_date(self, tmp_path):
        # This 8-K's reportDate (event) is 2022-06-30; it is dated by filing.
        filing, _ = _lookup("amcor", "1748790", "8-K", "2022-07-01", tmp_path)
        assert filing.accession_number == "0001104659-22-076855"

    def test_exact_date_picks_closest_period(self, tmp_path):
        filing, _ = _lookup("walmart", "104169", "10-K", "2018-12-31", tmp_path)
        assert filing.report_date == date(2019, 1, 31)

    def test_out_of_range_year_raises_with_nearby_periods(self, tmp_path):
        with pytest.raises(FilingNotFoundError, match="FY2010"):
            _lookup("walmart", "104169", "10-K", "FY2010", tmp_path)

    def test_exact_date_beyond_tolerance_raises(self, tmp_path):
        with pytest.raises(FilingNotFoundError, match="Nearby 10-Q periods"):
            _lookup("amcor", "1748790", "10-Q", "2024-06-30", tmp_path)

    def test_missing_form_raises(self, tmp_path):
        with pytest.raises(FilingNotFoundError):
            _lookup("walmart", "104169", "10-Q", "Q1 2022", tmp_path)
