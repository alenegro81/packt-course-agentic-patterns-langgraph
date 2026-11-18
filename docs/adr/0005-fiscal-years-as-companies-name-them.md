# ADR 0005: Fiscal years named as each company names them

- **Status:** accepted
- **Date:** 2026-11-18
- **Module:** cross-cutting (dataset, every question and answer)

## Context

ADR-0003 named a fiscal year after the calendar year it ends in (graphrag-benchmark's
convention). For four of the five course companies that is also how they name their years. Home
Depot is the exception: its year ending 2025-02-02 is its "fiscal 2024". The first live run of
Module 1 showed the cost: a brief put "2,347 stores at the end of fiscal 2024" (Home Depot's text)
next to "revenue FY2024" (our label for the year before), and a learner asking about "Home
Depot's fiscal 2024", in the 10-K's own words, would get the wrong year.

The course teaches agentic implementation, not fiscal calendars (instructor, 2026-11-18): the
dataset should follow the most common convention and not need a rule learners must remember.

## Decision

The dataset names every fiscal year as the company names it in its 10-K: Filing, Section, Chunk
and Fact `fiscal_year` all use the company's naming. `TEXT_YEARS` and `FACT_YEARS` are in that
naming too (Home Depot's FY2025 10-K is the year ending 2026-02-01).

- The EDGAR layer keeps its calendar naming (`fiscal_year_of`, `find_filing`). The dataset converts
  with the company's offset, computed from its own company facts by `fiscal_year_naming_offset`
  (0 for Walmart, Tesla, Microsoft, NVIDIA; 1 for Home Depot).
- `annual_facts` / `annual_facts_with_equivalents` take `naming_offset`; the fetch stage passes
  it, and asks `find_filing` for `year + offset`.
- The `company_fiscal_year` property is dropped from Fact nodes (it is now `fiscal_year`).

Supersedes the "Fiscal-year naming" bullet of ADR-0003.

## Alternatives considered

- *Keep ADR-0003's naming and convert in the question analysis:* every module's prompt or code
  would need the Home Depot rule, and the 10-K text would still contradict the labels.
- *Store both labels and let tools choose:* two year fields on every node invite mistakes in
  every Cypher query, for a distinction the course does not teach.

## Consequences

- Labels match the 10-K text and how analysts ask; questions and expected answers use one naming.
- "FY2024" no longer means the same calendar period for every company (Walmart's FY2024 ends
  2024-01-31, Home Depot's 2025-02-02). Comparisons by fiscal year are what analysts do anyway.
- Code that calls the EDGAR layer directly (Module 1 §1.3) must pass the offset, as `fetch` does.
- Changing it again means re-running `fetch` and `load --reset`.
