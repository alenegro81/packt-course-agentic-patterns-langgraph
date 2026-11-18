"""Stage 1 of the dataset build: SEC EDGAR -> `data/processed/` (ADR-0003).

For each course company:

* the 10-K of each year in `TEXT_YEARS`, turned into Item sections and chunks
  (`dataset.chunking`);
* every annual XBRL company fact for `FACT_YEARS`, as originally reported, plus a record per
  concept (name, label, description) for concept search.

Fiscal years are named as each company names them (ADR-0005): Walmart's year to 2025-01-31 is
its fiscal 2025, Home Depot's year to 2025-02-02 its fiscal 2024. The offset from the EDGAR
layer's calendar naming comes from the company's own facts (`fiscal_year_naming_offset`).

Output is JSON Lines, one file per node type, so `load` needs neither EDGAR nor the network
(except for the one-time embedding model download). Needs `EDGAR_USER_AGENT`; filings are cached
in `<DATA_DIR>/edgar_cache`, so re-running is cheap.
"""

import json
import logging
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentic_patterns.config import settings
from agentic_patterns.dataset.chunking import (
    chunk_section,
    html_to_text,
    make_splitter,
    split_items,
)
from agentic_patterns.dataset.companies import COMPANIES, FACT_YEARS, TEXT_YEARS, CourseCompany
from agentic_patterns.edgar import (
    AnnualFact,
    EdgarClient,
    Filing,
    FilingPeriod,
    annual_facts,
    find_filing,
    fiscal_year_naming_offset,
    get_edgar_client,
    load_company_facts,
    load_submissions,
)

logger = logging.getLogger(__name__)

FILES = ("companies", "filings", "sections", "chunks", "concepts", "facts")
# Concepts kept from the company facts: financial statements and the cover page (shares
# outstanding, public float)
FACT_TAXONOMIES = ("us-gaap", "dei")


def processed_dir() -> Path:
    return settings.data_dir / "processed"


# ---------------------------------------------------------------------------
# JSON Lines
# ---------------------------------------------------------------------------


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            n += 1
    return n


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


# ---------------------------------------------------------------------------
# Records (pure)
# ---------------------------------------------------------------------------


@dataclass
class Records:
    companies: list[dict[str, Any]] = field(default_factory=list)
    filings: list[dict[str, Any]] = field(default_factory=list)
    sections: list[dict[str, Any]] = field(default_factory=list)
    chunks: list[dict[str, Any]] = field(default_factory=list)
    concepts: list[dict[str, Any]] = field(default_factory=list)
    facts: list[dict[str, Any]] = field(default_factory=list)

    def extend(self, other: "Records") -> None:
        for name in FILES:
            getattr(self, name).extend(getattr(other, name))


def filing_records(
    company: CourseCompany,
    filing: Filing,
    fiscal_year: int,
    html: bytes,
    chunker: Callable[[Any], list[str]],
) -> Records:
    """The Filing for `fiscal_year` (the company's naming), its Item sections and their chunks.
    Chunk `sequence` runs across the whole filing, so (filing, sequence) gives document order."""
    assert filing.period_date is not None
    out = Records()
    out.filings.append({
        "accession_number": filing.accession_number,
        "cik": company.cik,
        "ticker": company.ticker,
        "form": filing.form,
        "fiscal_year": fiscal_year,
        "period_end": filing.period_date.isoformat(),
        "filing_date": filing.filing_date.isoformat() if filing.filing_date else None,
        "url": filing.url,
    })
    sequence = 0
    for order, section in enumerate(split_items(html_to_text(html))):
        section_id = f"{filing.accession_number}#{section.item}"
        texts = chunker(section)
        out.sections.append({
            "id": section_id,
            "accession_number": filing.accession_number,
            "ticker": company.ticker,
            "fiscal_year": fiscal_year,
            "item": section.item,
            "title": section.title,
            "order": order,
            "chunk_count": len(texts),
        })
        for text in texts:
            out.chunks.append({
                "id": f"{filing.accession_number}#{sequence:04d}",
                "section_id": section_id,
                "accession_number": filing.accession_number,
                "ticker": company.ticker,
                "fiscal_year": fiscal_year,
                "item": section.item,
                "sequence": sequence,
                "text": text,
            })
            sequence += 1
    return out


def fact_record(company: CourseCompany, fact: AnnualFact) -> dict[str, Any]:
    return {
        "id": f"{company.cik}:{fact.taxonomy}:{fact.concept}:{fact.unit}:{fact.fiscal_year}",
        "cik": company.cik,
        "ticker": company.ticker,
        "concept_id": f"{fact.taxonomy}:{fact.concept}",
        "concept": fact.concept,
        "label": fact.label,
        "unit": fact.unit,
        "fiscal_year": fact.fiscal_year,
        "period_start": fact.start.isoformat() if fact.start else None,
        "period_end": fact.end.isoformat(),
        "value": fact.value,
        "accession_number": fact.accession_number,
        "form": fact.form,
        "filed": fact.filed.isoformat(),
        "restated_value": fact.restated_value,
        "restated_accession": fact.restated_accession,
    }


def fact_records(
    company: CourseCompany,
    payload: dict[str, Any],
    fiscal_years: Iterable[int] = FACT_YEARS,
    naming_offset: int = 0,
) -> Records:
    """Every concept with at least one annual value in `fiscal_years`: one concept record and one
    fact per (unit, fiscal year). Years are named with `naming_offset` (see `annual_facts`)."""
    years = tuple(fiscal_years)
    out = Records()
    for taxonomy in FACT_TAXONOMIES:
        for name, data in payload.get("facts", {}).get(taxonomy, {}).items():
            facts = annual_facts(payload, f"{taxonomy}:{name}", years, naming_offset)
            if not facts:
                continue
            out.concepts.append({
                "id": f"{taxonomy}:{name}",
                "taxonomy": taxonomy,
                "name": name,
                "label": str(data.get("label") or name),
                "description": str(data.get("description") or ""),
            })
            out.facts.extend(fact_record(company, f) for f in facts)
    return out


# ---------------------------------------------------------------------------
# Fetch (network)
# ---------------------------------------------------------------------------


def fetch_company(
    client: EdgarClient, company: CourseCompany, chunker: Callable[[Any], list[str]]
) -> Records:
    submissions = load_submissions(client, company.cik)
    payload = load_company_facts(client, company.cik)
    offset = fiscal_year_naming_offset(payload) or 0
    out = Records()
    out.companies.append({
        "cik": company.cik,
        "ticker": company.ticker,
        "name": company.name,
        "sec_name": submissions.name,
        "fiscal_year_end": submissions.fiscal_year_end,
        "group": company.group,
    })
    for year in TEXT_YEARS:
        # find_filing names years by the calendar year they end in
        period = FilingPeriod(fiscal_year=year + offset)
        filing = find_filing(client, submissions, "10-K", period)
        logger.info("%s FY%d 10-K: %s", company.ticker, year, filing.url)
        records = filing_records(company, filing, year, client.get_bytes(filing.url), chunker)
        logger.info(
            "  %d sections, %d chunks", len(records.sections), len(records.chunks)
        )
        out.extend(records)
    out.extend(fact_records(company, payload, naming_offset=offset))
    logger.info("%s: %d concepts, %d facts", company.ticker, len(out.concepts), len(out.facts))
    return out


def fetch_all(
    companies: Iterable[CourseCompany] = COMPANIES, out_dir: Path | None = None
) -> dict[str, int]:
    """Fetch every company and write one JSON Lines file per node type. Returns the row counts."""
    from agentic_patterns.embeddings import count_tokens  # the tokenizer is only needed here

    splitter = make_splitter(count_tokens)
    client = get_edgar_client()
    records = Records()
    for company in companies:
        records.extend(fetch_company(client, company, lambda s: chunk_section(s, splitter)))
    out_dir = out_dir or processed_dir()
    # concepts are shared by companies: keep one record per concept
    records.concepts = list({c["id"]: c for c in records.concepts}.values())
    return {
        name: write_jsonl(out_dir / f"{name}.jsonl", getattr(records, name)) for name in FILES
    }
