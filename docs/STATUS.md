# Status

**Last updated:** 2026-10-14 · **Current module:** 0 (repository skeleton)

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
  embeddings, chunks ≤ ~450 tokens. `fastembed` 0.9.0 resolves (dry run); not yet added.

## Next session: start here

1. **Port the EDGAR layer** into `src/agentic_patterns/edgar/` from graphrag-benchmark
   `services/edgar/` (read `grb` `docs/adr/0002-edgar-sourcing-layer.md` first), with its
   fixture-based unit tests and one `e2e` connectivity test.
   `KNOWN_CIKS` only needs the five companies of ADR-0003.
2. Then 10-K chunking (Item tags, ≤ ~450 tokens), `scripts/build_dataset.py fetch` / `load`, the
   shared tool set and the question set (rest of Module 0 in PLAN.md). Measure `data/processed/`
   and settle D1d (commit vs release asset).

## Provisional decisions to confirm

D2 (Neo4j required), D3 (multi-provider), D4 (sync nodes), D7 (live workshop, Marp), D8 (fan-out
both ways). Applied in the skeleton; easy to change while no module code depends on them.
