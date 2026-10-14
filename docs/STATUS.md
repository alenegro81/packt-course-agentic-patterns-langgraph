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
- `git init` done; nothing committed yet.

## Next session: start here

1. **Settle D1a–D1c** (PLAN.md, open decisions): which companies and fiscal years, build script vs
   dump, embeddings. Propose concrete options before writing code.
2. **Port the EDGAR layer** into `src/agentic_patterns/edgar/` from graphrag-benchmark
   `services/edgar/` (read `grb` `docs/adr/0002-edgar-sourcing-layer.md` first), with its
   fixture-based unit tests and one `e2e` connectivity test.
3. Then 10-K chunking into Neo4j, `scripts/build_dataset.py`, the shared tool set and the question
   set (rest of Module 0 in PLAN.md).

## Provisional decisions to confirm

D2 (Neo4j required), D3 (multi-provider), D4 (sync nodes), D7 (live workshop, Marp), D8 (fan-out
both ways). Applied in the skeleton; easy to change while no module code depends on them.
