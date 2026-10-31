# Status

**Last updated:** 2026-10-31 · **Current module:** 1 (§1.0–§1.3 run live; dataset built)

## Done

- Kickoff documents: course brief for Packt, 3-hour outline, source map (28 examples plus 4
  optional, from four source projects), build plan.
- Decisions confirmed: SEC EDGAR as the dataset (ADR-0001), source code may be reused (ADR-0002),
  "extended ReAct" means the strategy / execute / evaluate split (PLAN.md, D6).
- Skeleton: Poetry project with lock file, `.venv` (Python 3.13.7), `config.py`, multi-provider
  `clients.py`, empty module subpackages, slides copied from "Beyond GraphRAG" and renamed,
  `.env.example`, `.gitignore`. 5 unit tests pass; ruff clean. Installed: LangGraph 1.2.15,
  LangChain 1.4.5, langchain-core 1.6.10.
- First commit `78f3bef` (planning docs, decisions, skeleton).
- D1a–D1c settled (ADR-0003): five companies (WMT, HD, TSLA learning; MSFT, NVDA held-out),
  annual facts FY2016–FY2025, 10-K text FY2023–FY2025; two-stage `build_dataset.py` (`fetch`,
  offline `load`) with `data/processed/` shipped; local `fastembed` `bge-small-en-v1.5`
  embeddings, chunks ≤ ~450 tokens.

- EDGAR layer ported to `src/agentic_patterns/edgar/` (uncommitted until reviewed). Nearly
  unchanged: client, rate limiter, cache, protocol, submissions, inline-XBRL clean-up.
  Simplified: `cik` (override map = the five course companies by name and ticker; no EDGAR HTML
  search fallback), `companyfacts` (no point-in-time `as_of`, no in-memory cache). Left out:
  `exhibits`. Stdlib `logging`; `lru_cache` factories as in `clients.py`; fetch cache in
  `<DATA_DIR>/edgar_cache`. 81 new unit tests (86 total) pass; ruff clean. The live checks in
  `tests/e2e/test_edgar_e2e.py` (KNOWN_CIKS names, Home Depot FY2025 10-K, Microsoft facts)
  have **not** been run: no `.env` yet.

- Dataset build code (uncommitted): `dataset/` (`companies`, `chunking`, `fetch`, `load`),
  `embeddings.py` (fastembed 0.9.1, tokenizer for chunk sizes), `clients.run_query` (uses
  `NEO4J_DATABASE`), `scripts/build_dataset.py fetch|load [--reset]`. Graph schema and simple
  chunker in ADR-0004 (proposed). Chunker checked on the FY2024/25 10-Ks of all five companies
  (graphrag-benchmark copies): 24 sections each, chunks ≤ 450 tokens.
- `config.py` now resolves `.env` and a relative `DATA_DIR` from the project root (notebooks run
  from `notebooks/`); `EMBEDDING_MODEL` setting. `.env` created from the template (placeholders).
- Module 1 notebook §1.0–§1.3 (`notebooks/module_01_workflow.ipynb`), graph composition in the
  notebook, helpers in `agentic_patterns/notebook.py` (`check_setup`, `show_graph`,
  `show_table`). §1.1–§1.2 run end to end on Ollama `gpt-oss:20b`; §1.3 run with stubbed EDGAR
  and Neo4j. The notebook is generated from a script kept outside the repository and saved
  without outputs. 124 unit tests pass; ruff clean.

- Dataset built (2026-10-31) into Neo4j database `packt.course.langgraph`: 5 companies,
  15 filings, 356 sections, 3,109 chunks, 959 concepts, 12,323 facts. `data/processed/` is
  13 MB. Every filing has 24 Items except the four with periods before 15 Dec 2023 (WMT, HD,
  MSFT, NVDA FY2023), which have no Item 1C: Cybersecurity was not yet required. EDGAR e2e
  tests pass (8). The whole Module 1 notebook runs live on Ollama `gpt-oss:20b`; the §1.2
  triage is right on all five questions. The Costco demo in §1.3 now passes the ticker `COST`:
  the resolver rejects a bare "Costco" (fuzzy score 1.25 < 1.5).

## Next session: start here

1. Finish the Azure OpenAI settings in `.env` (endpoint) and run the notebook on
   `gpt-5.4-mini`. Review ADR-0004; settle D1d (13 MB).
2. For §1.4, mind what the live run showed: consecutive 10-Ks repeat risk-factor paragraphs, so
   vector search returns near-duplicates across years (filter by year or deduplicate);
   Home Depot names its years one behind ours ("fiscal 2024" ends Feb 2025 = our FY2025), as in
   ADR-0003; the model's own arithmetic in briefs is unreliable (the HD brief claimed an 8% CAGR
   for ~4%), so growth rates belong in Python.
3. §1.3 `fetch_figures` takes the latest three years from the live API (FY2024–FY2026), which
   goes beyond the dataset's FY2025 and will drift; consider limiting it to `FACT_YEARS`.
4. §1.4 one-shot RAG: needs the retrieval utilities (`vector_search`, facts lookup) and the
   question set. Open points for it: status for out-of-scope questions (`out_of_scope`, used in
   §1.2, vs `insufficient_evidence`), and whether a bounded "widen the search" loop belongs in
   the fixed workflow. Timing of Module 1 postponed by the instructor.

## Provisional decisions to confirm

D2 (Neo4j required), D3 (multi-provider), D4 (sync nodes), D7 (live workshop, Marp), D8 (fan-out
both ways). Applied in the skeleton; easy to change while no module code depends on them.
