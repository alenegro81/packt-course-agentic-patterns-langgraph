# ADR-0001 — SEC EDGAR is the course dataset

**Status:** Accepted 2026-10-14 (decision D1 in `docs/PLAN.md`)

## Context

Every segment runs the same financial research questions so the effect of each pattern is
visible. The data must be free, reproducible on a learner's laptop, and rich enough to need tools:
figures across several years, narrative text, questions that a single lookup cannot answer.

The source projects used three kinds of data:

- 10-K PDFs ingested with Docling into a Neo4j chunk graph ("Beyond GraphRAG"), which needs a long
  ingestion step and a 2.3 GB embedding model;
- Sharadar fundamentals and prices (graphrag-benchmark's analyst, MIR), which is a paid feed;
- SEC EDGAR: the submissions index, XBRL company facts and filing HTML (graphrag-benchmark,
  MIR), which is free with a declared User-Agent.

## Decision

Use SEC EDGAR only.

- **Figures:** XBRL company facts (`data.sec.gov/api/xbrl/companyfacts/CIK##########.json`), as
  originally reported in each annual report. These tools replace the Sharadar tools wherever a
  source example uses them (for example the plan-and-execute v3 reference, SOURCE_MAP [S4.3]).
- **Text:** 10-K primary documents (HTML), split into chunks tagged with their Item (1, 1A, 7,
  8, …) and stored in Neo4j.
- **Access:** port graphrag-benchmark's `services/edgar/` (client with User-Agent, rate limiter,
  retry and URL-keyed cache; CIK resolution; filing index with fiscal-calendar selection; company
  facts) into `agentic_patterns.edgar`. Its design and the reasons for it are in
  graphrag-benchmark `docs/adr/0002-edgar-sourcing-layer.md`. For chunking, port the needed parts
  of graphrag-benchmark `services/document_service.py` and `services/document_items.py`, simplified.
- **Requests:** `EDGAR_REQUESTS_PER_SECOND` defaults to 5, below SEC's limit of 10.

## Why not

- *Reuse the "Beyond GraphRAG" corpus:* PDF ingestion is that course's subject, not this one's,
  and it ties learners to a heavy setup before the first pattern.
- *Sharadar:* learners cannot be required to buy a data subscription.
- *A non-financial toy domain:* loses the thread with the previous course and the real failure
  cases (multi-year questions, fiscal calendars, sign conventions) that motivate the patterns.

## Open points, settled

D1a (companies and years), D1b (delivery) and D1c (embeddings) are settled in
[ADR-0003](0003-dataset-scope-delivery-embeddings.md).
