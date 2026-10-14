# ADR-0002 — Code from the source projects may be reused directly

**Status:** Accepted 2026-10-14 (decision D5 in `docs/PLAN.md`)

## Context

The examples come from four projects: "Beyond GraphRAG", graphrag-benchmark, nlq and MIR (see
`docs/SOURCE_MAP.md`). The kickoff plan assumed we would re-implement everything, because ownership
of the code was unclear.

## Decision

All four projects were developed under GraphAware rights, so their code may be copied into the
course repository. Rules:

- **Copy, then adapt for teaching.** A course example must be readable in one sitting: strip
  logging noise, domain machinery that teaches nothing about the pattern (MIR's bitemporal
  `as_of`, blinding, gateway and Decimal paths; graphrag-benchmark's ContextGraph calls inside
  every node), and anything tied to a dataset we do not ship (Sharadar, the `spine` people
  database).
- **Infrastructure may be ported nearly unchanged** where it is not the subject of the lesson, for
  example the EDGAR client (ADR-0001).
- **Never import from the source projects** at run time; the course repository must work alone.
- Note the origin of a ported module in its docstring ("Adapted from graphrag-benchmark
  `services/edgar/client.py`"), so the source map stays traceable.

## Why not

- *Re-implement everything:* slower, and the production versions encode lessons (budgets,
  routing rules, prompt fixes) that a fresh rewrite would lose.
