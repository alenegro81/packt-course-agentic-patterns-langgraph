from datetime import date, timedelta

from agentic_patterns.dataset.companies import company_by_ticker
from agentic_patterns.dataset.fetch import fact_records, filing_records, read_jsonl, write_jsonl
from agentic_patterns.edgar import Filing

WALMART = company_by_ticker("wmt")


def _facts_payload() -> dict:
    def entry(fy_end: str, val: float, filed: str, accn: str) -> dict:
        start = (date.fromisoformat(fy_end) - timedelta(days=364)).isoformat()
        return {"start": start, "end": fy_end, "val": val, "accn": accn, "fy": int(fy_end[:4]),
                "fp": "FY", "form": "10-K", "filed": filed}

    return {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "label": "Revenues", "description": "Total revenue.",
                    "units": {"USD": [
                        entry("2024-01-31", 648.1, "2024-03-15", "A-2024"),
                        entry("2015-01-31", 485.7, "2015-03-20", "A-2015"),  # outside FY window
                    ]},
                },
                "OnlyOld": {
                    "label": "Only old", "units": {"USD": [
                        entry("2014-01-31", 1.0, "2014-03-20", "A-2014"),
                    ]},
                },
            },
            "ifrs-full": {
                "Revenue": {"label": "Revenue", "units": {"USD": [
                    entry("2024-01-31", 1.0, "2024-03-15", "A-2024"),
                ]}},
            },
        }
    }


def test_fact_records_keep_window_concepts_and_us_gaap_dei_only():
    out = fact_records(WALMART, _facts_payload(), fiscal_years=range(2016, 2026))
    assert [c["id"] for c in out.concepts] == ["us-gaap:Revenues"]
    assert out.concepts[0]["description"] == "Total revenue."
    [fact] = out.facts
    assert fact["id"] == f"{WALMART.cik}:us-gaap:Revenues:USD:2024"
    assert (fact["ticker"], fact["fiscal_year"], fact["value"]) == ("WMT", 2024, 648.1)
    assert fact["concept_id"] == "us-gaap:Revenues"
    assert fact["accession_number"] == "A-2024"


def test_fact_records_name_years_with_the_offset():
    # a Home Depot style company: the year ending 2024-01-31 is its fiscal 2023
    out = fact_records(WALMART, _facts_payload(), fiscal_years=[2023], naming_offset=1)
    [fact] = out.facts
    assert (fact["fiscal_year"], fact["value"]) == (2023, 648.1)
    assert fact["id"].endswith(":USD:2023")


def test_filing_records_number_chunks_across_sections():
    filing = Filing(
        cik=WALMART.cik, accession_number="0000104169-24-000056", form="10-K",
        filing_date=date(2024, 3, 15), report_date=date(2024, 1, 31), primary_document="wmt.htm",
    )
    html = b"""<div>FORM 10-K</div>
      <div>Item 1. Business</div><div>We sell groceries.</div>
      <div>Item 7. MD&amp;A</div><div>Sales grew.</div>"""
    out = filing_records(WALMART, filing, 2024, html, chunker=lambda s: s.text.splitlines())

    assert out.filings[0]["fiscal_year"] == 2024
    assert out.filings[0]["url"].endswith("/104169/000010416924000056/wmt.htm")
    assert [s["item"] for s in out.sections] == ["0", "1", "7"]
    assert [s["chunk_count"] for s in out.sections] == [1, 2, 2]
    assert [c["sequence"] for c in out.chunks] == [0, 1, 2, 3, 4]
    assert out.chunks[2]["section_id"] == "0000104169-24-000056#1"
    assert out.chunks[2]["text"] == "We sell groceries."
    assert {c["ticker"] for c in out.chunks} == {"WMT"}


def test_jsonl_round_trip(tmp_path):
    rows = [{"a": 1, "when": date(2024, 1, 31)}, {"a": 2, "text": "café"}]
    assert write_jsonl(tmp_path / "x.jsonl", rows) == 2
    assert list(read_jsonl(tmp_path / "x.jsonl")) == [
        {"a": 1, "when": "2024-01-31"}, {"a": 2, "text": "café"}
    ]
