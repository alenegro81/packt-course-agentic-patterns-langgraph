"""EDGAR filing index (`data.sec.gov/submissions/CIK##########.json`) and filing selection by
period.

`filings.recent` only holds the latest ~1,000 filings (or one year, whichever is more). Frequent
filers push their older 10-Ks out of it within months, so older history is read from the
`filings.files` pages, fetched lazily and only when the target period is not in `recent`.

Fiscal periods (ADR-0003): a fiscal year is the calendar year in which it ends (Walmart's
FY2018 ends 2018-01-31), except that 52/53-week years ending in the first week of January belong
to the previous year. (The course dataset renames them as each company does: ADR-0005.) Quarters are fiscal quarters, placed using the company's `fiscalYearEnd`
(Best Buy's Q2 FY2024 ends in July 2023).

Adapted from graphrag-benchmark `services/edgar/submissions.py`.
"""

import calendar
import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any

from agentic_patterns.edgar.protocols import DocumentFetcher

logger = logging.getLogger(__name__)

SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik10}.json"
_SUBMISSIONS_PAGE_URL = "https://data.sec.gov/submissions/{name}"
_ARCHIVES_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession_nodash}/{document}"

# How far a filing's period may be from the requested date and still count as a match.
# A 20-F may be filed up to four months after year end.
_TOLERANCE_DAYS = {"10-K": 120, "20-F": 200, "10-Q": 60, "8-K": 31}
# Annual reports: a domestic issuer's 10-K and a foreign private issuer's 20-F
ANNUAL_REPORT_FORMS = ("10-K", "20-F")
_DEFAULT_TOLERANCE_DAYS = 60
# Days a 52/53-week period may overrun its nominal fiscal-year-end date.
_FYE_SLACK_DAYS = 7


# ---------------------------------------------------------------------------
# Identifiers and URLs
# ---------------------------------------------------------------------------


def normalize_cik(cik: str | int) -> str:
    """Canonical CIK: digits only, no zero padding ("CIK0000320193" -> "320193")."""
    text = str(cik).strip()
    if text.upper().startswith("CIK"):
        text = text[3:]
    if not text.isdigit():
        raise ValueError(f"Invalid CIK '{cik}'")
    return text.lstrip("0") or "0"


def pad_cik(cik: str | int) -> str:
    """Ten-digit zero-padded CIK, as used in `data.sec.gov` URLs."""
    return normalize_cik(cik).zfill(10)


def filing_document_url(cik: str | int, accession_number: str, document: str) -> str:
    return _ARCHIVES_URL.format(
        cik=normalize_cik(cik),
        accession_nodash=accession_number.replace("-", ""),
        document=document,
    )


# ---------------------------------------------------------------------------
# Periods
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FilingPeriod:
    """What the caller asked for: a fiscal year, a fiscal quarter, or a date."""

    fiscal_year: int | None = None
    quarter: int | None = None
    exact_date: date | None = None

    def nominal_end(self) -> date:
        """Calendar approximation of the period end (Dec 31 for a bare year), used when the
        company's fiscal calendar is unknown."""
        if self.exact_date is not None:
            return self.exact_date
        assert self.fiscal_year is not None
        if self.quarter is not None:
            month = self.quarter * 3
            return date(self.fiscal_year, month, calendar.monthrange(self.fiscal_year, month)[1])
        return date(self.fiscal_year, 12, 31)

    def describe(self) -> str:
        if self.exact_date is not None:
            return self.exact_date.isoformat()
        if self.quarter is not None:
            return f"Q{self.quarter} FY{self.fiscal_year}"
        return f"FY{self.fiscal_year}"


def parse_period(text: str) -> FilingPeriod:
    """Parse 'FY2022', '2022', 'Q2 2023', '2023Q2' or 'YYYY-MM-DD'."""
    s = text.strip()
    if re.match(r"^\d{4}-\d{2}-\d{2}$", s):
        return FilingPeriod(exact_date=datetime.strptime(s, "%Y-%m-%d").date())
    if s.upper().startswith("FY"):
        s = s[2:].strip()
    if re.match(r"^\d{4}$", s):
        return FilingPeriod(fiscal_year=int(s))
    m = re.match(r"^Q([1-4])\s+(\d{4})$", s, re.IGNORECASE) or re.match(
        r"^(\d{4})\s*Q([1-4])$", s, re.IGNORECASE
    )
    if m:
        a, b = m.group(1), m.group(2)
        quarter, year = (int(a), int(b)) if len(a) == 1 else (int(b), int(a))
        return FilingPeriod(fiscal_year=year, quarter=quarter)
    raise ValueError(
        f"Cannot parse fiscal_year '{text}'. "
        "Use 'FY2022', '2022', 'Q2 2023', or an explicit 'YYYY-MM-DD' date."
    )


def fiscal_year_of(period_end: date) -> int:
    """Fiscal year a period ending on `period_end` is named after."""
    if period_end.month == 1 and period_end.day <= _FYE_SLACK_DAYS:
        return period_end.year - 1
    return period_end.year


def fiscal_year_end_date(fiscal_year: int, fiscal_year_end: str | None) -> date:
    """Nominal end of `fiscal_year` for a company whose `fiscalYearEnd` is 'MMDD'."""
    if not fiscal_year_end or not re.match(r"^\d{4}$", fiscal_year_end):
        return date(fiscal_year, 12, 31)
    month, day = int(fiscal_year_end[:2]), int(fiscal_year_end[2:])
    year = fiscal_year + 1 if month == 1 and day <= _FYE_SLACK_DAYS else fiscal_year
    return date(year, month, min(day, calendar.monthrange(year, month)[1]))


def _shift_months(d: date, months: int) -> date:
    index = d.year * 12 + (d.month - 1) + months
    year, month = divmod(index, 12)
    month += 1
    # Keep month-end dates at month end (Jun 30 - 3 months = Mar 31).
    at_month_end = d.day == calendar.monthrange(d.year, d.month)[1]
    last = calendar.monthrange(year, month)[1]
    return date(year, month, last if at_month_end else min(d.day, last))


# ---------------------------------------------------------------------------
# Submissions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Filing:
    cik: str
    accession_number: str
    form: str
    filing_date: date | None
    report_date: date | None
    primary_document: str

    @property
    def url(self) -> str:
        return filing_document_url(self.cik, self.accession_number, self.primary_document)

    @property
    def index_url(self) -> str:
        return filing_document_url(
            self.cik, self.accession_number, f"{self.accession_number}-index.htm"
        )

    @property
    def period_date(self) -> date | None:
        """The date this filing is "about": the period end for periodic reports, the filing
        date for 8-Ks (whose `reportDate` is the event date)."""
        if self.form.startswith("8-K"):
            return self.filing_date or self.report_date
        return self.report_date or self.filing_date


@dataclass
class CompanySubmissions:
    """Identity fields of the submissions payload, plus its raw filings block."""

    cik: str
    name: str
    tickers: list[str]
    fiscal_year_end: str | None
    former_names: list[str]
    _filings: dict[str, Any] = field(repr=False, default_factory=dict)


def _parse_date(raw: Any) -> date | None:
    if not raw:
        return None
    try:
        return datetime.strptime(str(raw)[:10], "%Y-%m-%d").date()
    except ValueError:
        return None


def _iter_columns(cik: str, columns: dict[str, list[Any]]) -> Iterator[Filing]:
    """EDGAR ships filings as parallel arrays keyed by field name."""
    accessions = columns.get("accessionNumber", [])
    n = len(accessions)
    forms = columns.get("form", [""] * n)
    filing_dates = columns.get("filingDate", [None] * n)
    report_dates = columns.get("reportDate", [None] * n)
    documents = columns.get("primaryDocument", [""] * n)
    for i in range(n):
        yield Filing(
            cik=cik,
            accession_number=str(accessions[i]),
            form=str(forms[i]),
            filing_date=_parse_date(filing_dates[i]),
            report_date=_parse_date(report_dates[i]),
            primary_document=str(documents[i] or ""),
        )


def load_submissions(client: DocumentFetcher, cik: str | int) -> CompanySubmissions:
    """Fetch the submissions index (always from the network: it is mutable)."""
    payload = client.get_json(SUBMISSIONS_URL.format(cik10=pad_cik(cik)), immutable=False)
    return CompanySubmissions(
        cik=normalize_cik(cik),
        name=str(payload.get("name", "")),
        tickers=[str(t) for t in payload.get("tickers", [])],
        fiscal_year_end=payload.get("fiscalYearEnd") or None,
        former_names=[str(f.get("name", "")) for f in payload.get("formerNames", [])],
        _filings=payload.get("filings", {}),
    )


def iter_filings(client: DocumentFetcher, submissions: CompanySubmissions) -> Iterator[Filing]:
    """All filings, newest first: `filings.recent`, then each `filings.files` page, fetched only
    when the consumer iterates that far."""
    yield from _iter_columns(submissions.cik, submissions._filings.get("recent", {}))
    for page in submissions._filings.get("files", []):
        url = _SUBMISSIONS_PAGE_URL.format(name=page["name"])
        logger.info("Reading older filings page %s", url)
        yield from _iter_columns(submissions.cik, client.get_json(url, immutable=False))


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------


class FilingNotFoundError(ValueError):
    pass


def _target_date(period: FilingPeriod, fye: str | None) -> date | None:
    """Date to match by proximity, or None when `period` is matched by fiscal year."""
    if period.exact_date is not None:
        return period.exact_date
    assert period.fiscal_year is not None
    if period.quarter is not None:
        year_end = fiscal_year_end_date(period.fiscal_year, fye)
        return _shift_months(year_end, -(4 - period.quarter) * 3)
    return None


def _in_fiscal_year(filing: Filing, form_type: str, fiscal_year: int, fye: str | None) -> bool:
    d = filing.period_date
    if d is None:
        return False
    if form_type in ANNUAL_REPORT_FORMS:
        # Robust to fiscal-year-end changes over a company's history.
        return fiscal_year_of(d) == fiscal_year
    slack = timedelta(days=_FYE_SLACK_DAYS)
    start = fiscal_year_end_date(fiscal_year - 1, fye) + slack
    end = fiscal_year_end_date(fiscal_year, fye) + slack
    return start < d <= end


def find_filing(
    client: DocumentFetcher,
    submissions: CompanySubmissions,
    form_type: str,
    period: FilingPeriod,
) -> Filing:
    """The `form_type` filing for `period`.

    * Fiscal year only: the latest `form_type` filing in that fiscal year.
    * Fiscal quarter or explicit date: the filing whose period is closest to the target, within
      a per-form tolerance.

    Amendments (`10-K/A`) are not considered. Raises `FilingNotFoundError` naming the nearest
    available periods.
    """
    fye = submissions.fiscal_year_end
    target = _target_date(period, fye)
    tolerance = timedelta(days=_TOLERANCE_DAYS.get(form_type, _DEFAULT_TOLERANCE_DAYS))

    if target is not None:
        lower_bound = target - tolerance
    else:
        assert period.fiscal_year is not None
        lower_bound = fiscal_year_end_date(period.fiscal_year - 1, fye) - tolerance

    best: tuple[int, Filing] | None = None
    seen: list[Filing] = []
    for filing in iter_filings(client, submissions):
        # Filed before the window opens: nothing older can match (newest first).
        if filing.filing_date is not None and filing.filing_date < lower_bound:
            break
        if filing.form != form_type or filing.period_date is None:
            continue
        seen.append(filing)
        if target is None:
            assert period.fiscal_year is not None
            if _in_fiscal_year(filing, form_type, period.fiscal_year, fye):
                best = (0, filing)
                break  # newest first: the latest filing of that fiscal year
            continue
        delta = abs((filing.period_date - target).days)
        if delta <= tolerance.days and (best is None or delta < best[0]):
            best = (delta, filing)

    if best is None:
        periods = {f.period_date.isoformat() for f in seen if f.period_date}
        nearby = ", ".join(sorted(periods, reverse=True)[:6])
        raise FilingNotFoundError(
            f"No {form_type} filing for {period.describe()} found for CIK={submissions.cik} "
            f"('{submissions.name}', fiscal year end {fye or 'unknown'})."
            + (f" Nearby {form_type} periods: {nearby}." if nearby else "")
        )

    filing = best[1]
    logger.info(
        "%s %s for '%s' -> accession=%s, period=%s",
        period.describe(), form_type, submissions.name, filing.accession_number,
        filing.period_date,
    )
    return filing
