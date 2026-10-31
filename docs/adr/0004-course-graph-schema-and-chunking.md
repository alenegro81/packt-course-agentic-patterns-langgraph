# ADR 0004: Course graph schema and a simple 10-K chunker

- **Status:** proposed
- **Date:** 2026-10-31
- **Module:** 0 (dataset), used by every module

## Context

ADR-0003 fixed what goes into the dataset (five companies, facts FY2016–FY2025, 10-K text
FY2023–FY2025) and how it reaches learners (`build_dataset.py fetch` / `load`), but not the shape
of the graph or how 10-K HTML becomes chunks. Every tool from Module 1 on queries this graph, so
its labels and properties are expensive to change later.

Ingestion is not a topic of this course: it was taught in "Beyond GraphRAG". The instructor asked
for a simple graph, built by a script, with a short notebook check in Module 1 (2026-10-31).

## Decision

**Schema.**

```
(:Company {cik, ticker, name, sec_name, fiscal_year_end, group})
  -[:FILED]->(:Filing {accession_number, form, fiscal_year, period_end, filing_date, url})
  -[:HAS_SECTION]->(:Section {id, item, title, order, chunk_count})
  -[:HAS_CHUNK]->(:Chunk {id, text, sequence, ticker, fiscal_year, item, accession_number, embedding})
(:Chunk)-[:NEXT]->(:Chunk)                              # document order within a filing
(:Company)-[:REPORTED]->(:Fact {concept, label, unit, fiscal_year, value, period_*, filed,
                                accession_number, restated_*})
(:Fact)-[:OF_CONCEPT]->(:Concept {id, taxonomy, name, label, description})
(:Fact)-[:REPORTED_IN]->(:Filing)                       # only for filings whose text is loaded
```

- Chunks repeat `ticker`, `fiscal_year` and `item`, so searches filter without a traversal.
- Indexes: uniqueness constraints on every id; a vector index `chunk_embedding` sized from the
  model; fulltext `chunk_text` (chunk text) and `concept_text` (concept name, label, description);
  lookup indexes on `Chunk(ticker, fiscal_year)` and `Fact(ticker, concept, fiscal_year)`.
- Facts: **every** `us-gaap` and `dei` concept with an annual 10-K value in FY2016–FY2025, as
  originally reported (`edgar.companyfacts.annual_facts`), not a hand-picked list. `Concept` nodes
  carry the descriptions that concept search (Module 2) needs.

**Chunker** (`dataset/chunking.py`): HTML → text lines (one per block, one per table row with
cells joined by `|`, hidden inline XBRL removed) → Item sections → `RecursiveCharacterTextSplitter`
with ≤ 450 tokens counted by the embedding model's tokenizer, 50 tokens overlap.

- An Item heading is a line that starts with `Item N`. The body starts at the "Item 1" heading
  followed by the most text (so not the table of contents); everything before it is section `0`
  (cover page and table of contents). After that, each Item's first heading wins and a repeated
  heading (running page header) continues the open section.
- Section titles are the standard Form 10-K titles, the same for every company.

Checked on the FY2024/FY2025 10-Ks of all five companies (graphrag-benchmark copies): each splits
into the expected 24 sections, every chunk ≤ 450 tokens; Walmart's Items 7 and 8 are in the main
document (its Exhibit 13 merge, needed until fiscal 2018, is not needed here).

## Alternatives considered

- *Port graphrag-benchmark's style-aware chunker* (`document_service.py` + `document_items.py`,
  ~1,300 lines): better headings inside Items and a page model, but a large port for a topic the
  course does not teach. Can replace `chunking.py` later without changing the schema.
- *A hand-picked list of headline facts:* smaller, but Module 2's concept search and multi-year
  questions need the long tail (e.g. a company-specific capex concept).
- *Chunks directly under `Filing`, no `Section`:* simpler, but "fetch Item 7 of the FY2024 10-K"
  is a natural tool and a natural traversal to teach.
- *The "Beyond GraphRAG" schema (`Company-HAS_DOCUMENT-Document-HAS_CHUNK-Chunk`, string ids):*
  no Items and no figures; the SEC accession number is the natural filing id.

## Consequences

- Section `0` mixes the cover page, table of contents and forward-looking-statements notice.
- Filers that put content under an unexpected Item keep it there: NVIDIA's Item 8 only points to
  its financial statements, which are under Item 15. Questions and tools must not assume Item 8
  holds the statements.
- Page footers such as "Fiscal 2024 Form 10-K | 79" remain in the text.
- First build: 959 concepts and 12,323 facts (6.8 MB), 3,109 chunks (5.8 MB); with the other files
  `data/processed/` is 13 MB (D1d). Filings for periods before 15 Dec 2023 have no Item 1C.
