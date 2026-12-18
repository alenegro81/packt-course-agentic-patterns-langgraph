# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Packt course (live workshop, 3 hours): **Agentic Pattern Implementation with LangGraph**. Five
patterns, each shown in textbook form and then in the version that held up in production: fixed
workflow, ReAct (classic, then extended into strategy / execute / evaluate nodes), reflection
(generator and reviewer as two calls, routing in Python), plan-and-execute (a fixed plan with a checker, a
curating replanner, sub-question agents with a joiner; ADR-0010), and agentic memory (the state, a thread for a conversation of several turns, a decision trace and extracted entities with Neo4j Agent Memory; ADR-0009). One domain
throughout: financial research questions over SEC EDGAR data.

## Read first, every session

1. `docs/STATUS.md`: where the work stands and what the next step is.
2. `docs/PLAN.md`: module checklist; confirmed, provisional and open decisions.
3. `docs/SOURCE_MAP.md`: where every example comes from, with excerpts. Read the entry for an
   example before implementing it, then read the source file it names.
4. `docs/COURSE_OUTLINE.md`: what each segment teaches and in what order.

`docs/COURSE_BRIEF.md` is the learner-facing description for Packt: keep it free of internal
project names and paths.

## Source projects (read-only references)

| Key | Path |
|---|---|
| `bgr` | `~/Dropbox/prj-graphaware/packt-course-beyond-graphrag` (previous Packt course) |
| `grb` | `~/Dropbox/prj-graphaware/graphrag-benchmark` |
| `nlq` | `~/Dropbox/prj-graphaware/nlq` |
| `mir` | `~/Dropbox/my-projects/mir` |

Code may be copied from all four (ADR-0002), then adapted for teaching: strip domain machinery
that teaches nothing about the pattern (MIR's bitemporal `as_of`, blinding, gateway; per-node
ContextGraph logging; Sharadar). Never import from them at run time. Note the origin of a ported
module in its docstring ("Adapted from graphrag-benchmark `services/edgar/client.py`").

## Setup and commands

The project virtualenv is `./.venv` (Python 3.13). Poetry is installed inside it.

```bash
source .venv/bin/activate && poetry install   # install / update dependencies
cp .env.example .env                          # then fill in provider, Neo4j, EDGAR_USER_AGENT
.venv/bin/pytest                              # unit tests (e2e deselected by default)
.venv/bin/pytest -m e2e                       # live Neo4j / EDGAR / LLM; skips when not configured
.venv/bin/ruff check src tests scripts
```

Run Poetry only with `.venv` active (or `VIRTUAL_ENV` pointing at it); otherwise it creates a
second environment in its cache directory.

## Layout

```
src/agentic_patterns/
  config.py        # pydantic-settings, reads .env; import `settings` from here
  clients.py       # build_llm / get_llm (LLM_PROVIDER: openai | azure_openai | anthropic | ollama), get_driver
  edgar/           # Module 0: SEC EDGAR client, CIK, filings, company facts (port of grb services/edgar)
  common/          # shared tools, retrieval, question analysis, answers/statuses, metering, question set
  m1_workflow/ m2_react/ m3_reflection/ m4_plan_execute/ m5_memory/   # one per course module
notebooks/         # one per module (teaching entry point)
scripts/           # dataset build and other runnable jobs
slides/            # Marp decks; read slides/CLAUDE.md before editing
tests/unit/        # no I/O; tests/e2e/ for live services
docs/              # course planning: STATUS, PLAN, SOURCE_MAP, OUTLINE, BRIEF, adr/
```

## Conventions carried over from the source projects

- **Nodes are plain functions** `state → partial update`, callable in a notebook without the graph;
  dependencies injected with `functools.partial` or closures, never stored in state.
- **Decide in nodes, route by reading.** Routing functions are pure and read the state; LangGraph
  drops writes made in routers and drops undeclared state keys.
- **The model proposes, Python decides.** Plans are validated in code; budgets (rounds, retries, LLM
  calls) are counted in code; a reviewer returns a typed verdict and a pure function routes it.
- **LLM-facing schemas put the decision field last** (reasoning before decision). Prefer flat
  optional fields to `Union` / nested optional models: some providers' structured output rejects
  `oneOf`.
- **Tool docstrings are the only tool prompt.** Strategy prompts carry sequencing hints only. Each
  module binds exactly the tools its prompt mentions (`MODULE_N_TOOLS` / `MODULE_N_STRATEGY_PROMPT`).
- **Honest statuses:** `answered`, `partial` (with covered and missing items), `insufficient_evidence`,
  `out_of_scope` (a company or question the course data does not cover; decided before retrieval).
- The provider is a setting, never chosen in pattern code: always `get_llm()`.
- Unit-test every pure routing and validation function (routers, `validate_plan`, waves, budgets).

## Working agreement

- Before writing a module's code, propose its state, schemas and node signatures and have them
  reviewed; then implement.
- When the docs are silent on something you need, say so and propose options; do not pick one
  quietly. At the end of a session, list the decisions you made that the docs did not cover.
- At a checkpoint: tick `docs/PLAN.md`, update `docs/STATUS.md`, record non-obvious or
  hard-to-reverse choices as ADRs in `docs/adr/` (template in `docs/adr/template.md`).
- Ask before committing; the user pushes.
