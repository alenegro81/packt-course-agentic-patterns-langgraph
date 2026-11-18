# Status

**Last updated:** 2026-11-18 · **Current module:** 2 (Module 1 §1.0–§1.4 done; its slides and timing deferred)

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

- 2026-11-18: fiscal years renamed as each company names them (ADR-0005, supersedes that part
  of ADR-0003); dataset rebuilt (3,131 chunks, 12,334 facts). `out_of_scope` added to the honest
  statuses (CLAUDE.md). §1.3 figures limited to `TEXT_YEARS`. New `common/retrieval.py` and
  `common/questions.py` (6 questions) with unit tests. §1.4 written and run live on Azure OpenAI
  `gpt-5.4-mini`: baseline fails the comparison (q4) as intended; the graph gets the expected
  status on all six questions. The notebook generator script is gone: the notebook is now edited
  directly (outputs never saved).

## Next session: start here

Module 2 (ReAct). Module 1 slides and timing are deferred by the instructor (2026-11-18).

1. Read the Module 2 entries in `docs/SOURCE_MAP.md` (`[S2.1]`–`[S2.8]`) and their source files,
   and segment 2 in `docs/COURSE_OUTLINE.md`.
2. Open question: Module 1 keeps graph composition in the notebook (PLAN.md), but the Module 2
   checklist lists `m2_react/*.py` files. Decide where Module 2's graphs live.
3. `common/tools.py`: wrap `common/retrieval.py` as tools (docstrings as the only tool prompt)
   and add fulltext chunk search and section fetch; `MODULE_2_TOOLS` / `MODULE_2_STRATEGY_PROMPT`.
4. Propose state, schemas and node signatures for 2a (prebuilt, hand-written loop) and 2b
   (strategy / execute / evaluate / answer) for review before writing code.

Deferred: Module 1 slides (`slides/modules/module_01_workflow.md`; read `slides/CLAUDE.md`
first) and timing (segment 1 has 25 minutes; §1.0–§1.4 takes more). Review ADR-0004 (proposed);
settle D1d (13 MB).

## Provisional decisions to confirm

D2 (Neo4j required), D3 (multi-provider), D4 (sync nodes), D7 (live workshop, Marp), D8 (fan-out
both ways). Applied in the skeleton; easy to change while no module code depends on them.
