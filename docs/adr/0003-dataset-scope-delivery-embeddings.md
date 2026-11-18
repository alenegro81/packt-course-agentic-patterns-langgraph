# ADR-0003 — Dataset scope, delivery and embeddings

**Status:** Accepted 2026-10-14 (decisions D1a, D1b, D1c in `docs/PLAN.md`; settles the open
points of ADR-0001)

## Context

ADR-0001 chose SEC EDGAR and left three questions open: which companies and years, how the data
reaches learners, and how chunks are embedded. Constraints:

- The workshop is live and three hours long: setup must not depend on SEC being reachable on the
  day, and must not need a multi-gigabyte download.
- The question set has fixed expected answers, so the data must not drift between runs.
- Module 5 evaluates playbook guidance on *learning* vs *held-out* companies `[S5.6]`, so the set
  needs enough companies for both groups.
- Fiscal calendars are a teaching point (52/53-week years, non-December year ends), so the set
  should include them.
- Module 1 starts from `embed → retrieve` `[S1.1]`, so semantic search is needed from the first
  segment, whatever LLM provider the learner uses (D3); Anthropic has no embeddings API.
- Both source projects embed with `bge-m3` (1024 dimensions, about 2.3 GB, needs torch), the
  setup weight ADR-0001 rejected for this course.

## Decision

**D1a — Companies and years.**

| Company | Fiscal year end | Module 5 group |
|---|---|---|
| Walmart | January 31 | learning |
| Home Depot | Sunday nearest January 31 (52/53 weeks) | learning |
| Tesla | December 31 | learning |
| Microsoft | June 30 | held-out |
| NVIDIA | last Sunday of January (52/53 weeks) | held-out |

All five were in graphrag-benchmark's playbook evaluation, with the same learning / held-out
split, so its question banks and documented failure cases (for example Home Depot's fiscal-year
labels) carry over.

- **Fixed fiscal years**, never "the latest N", so expected answers do not drift.
- **Figures:** annual company facts (10-K, `fp = FY`) for FY2016–FY2025.
- **Text:** 10-K primary documents for FY2023–FY2025, three per company, fifteen in total.
- **Fiscal-year naming** follows graphrag-benchmark (its ADR-0002): a fiscal year is the calendar
  year in which it ends, except that a 52/53-week year ending in the first week of January counts
  towards the previous year. 10-Ks are matched on the `reportDate` year. *Superseded by ADR-0005
  (2026-11-18): the dataset names years as each company does; the EDGAR layer keeps this rule.*

**D1b — Delivery: a two-stage build script plus a prepared snapshot.**

- `scripts/build_dataset.py fetch`: EDGAR → 10-K HTML → Item-tagged chunks, and company facts →
  filtered annual facts; writes `data/processed/` (chunks JSONL, facts JSON). Needs the network
  and `EDGAR_USER_AGENT`.
- `scripts/build_dataset.py load`: `data/processed/` → Neo4j (schema, nodes, fulltext index),
  computes embeddings, creates the vector index. Offline; never calls EDGAR.
- The course ships `data/processed/`. Learners run only `load`; `fetch` remains for rebuilding or
  adding a company.
- The snapshot holds no embeddings, so changing the embedding model does not invalidate it.

**D1c — Embeddings: local ONNX via `fastembed`, `BAAI/bge-small-en-v1.5`.**

- 384 dimensions, about 130 MB, no torch, no API key, the same for every LLM provider.
- Its input limit is 512 tokens, so the chunker targets at most about 450 tokens per chunk (counted
  with the model's tokenizer). Fulltext search complements it for exact terms and figures.
- The vector index dimension is read from the model, never hard-coded.
- Verified 2026-10-14: `fastembed` 0.9.0 resolves against the project's Python range; it adds 13
  packages (`onnxruntime`, `tokenizers`, `huggingface-hub`, …). It is added with the loader code.

## Why not

- *Apple, 3M, Microsoft, Walmart (continuity with "Beyond GraphRAG"):* fewer documented failure
  cases, and a two-against-two split is thin for Module 5.
- *Three companies:* a two-against-one split cannot support the Module 5 evaluation.
- *Five years of 10-K text:* about 1.7 times the chunks and load time for little teaching gain;
  ten years of figures already make the multi-year questions real.
- *Live build only:* every learner depends on SEC and needs a User-Agent on workshop day.
- *A Neo4j dump:* binds the dataset to one embedding model and a dump-format version, is awkward
  to import on Aura Free, and still needs the script to regenerate.
- *Provider embeddings behind a setting:* a second code path, and Anthropic users would need
  another key anyway. Can be added later without changing the snapshot.
- *`bge-m3` via sentence-transformers:* best quality and long inputs, but 2.3 GB plus torch.
- *Fulltext only in Modules 1–2:* rewrites `[S1.1]` and delays the `semantic_search` tool.

## Consequences

- `load` needs only Neo4j and a one-time model download of about 130 MB; no SEC access, no API key.
- Chunks are small (≤ about 450 tokens), so section fetch and neighbouring-chunk tools matter more
  for the agents.
- Microsoft's FY2026 10-K is filed but outside the window: a natural `insufficient_evidence` case
  for the question set.
- The EDGAR layer's cache must not be needed at `load` time; `fetch` keeps graphrag-benchmark's
  cache behaviour (immutable `/Archives/` URLs cached, other endpoints refetched).
- Open: whether `data/processed/` is committed or published as a release asset. Decide once its
  size is measured (estimate: about 15 MB raw, 4 MB compressed).
