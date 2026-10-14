# Implementation plan

Scope of the course repository, one section per segment of [COURSE_OUTLINE.md](COURSE_OUTLINE.md).
Source examples are referenced by ID from [SOURCE_MAP.md](SOURCE_MAP.md).

Status legend: ✅ done · 🚧 in progress · ⬜ not started

---

## Decisions

### Confirmed (2026-10-14)

| ID | Decision | Outcome | Record |
|---|---|---|---|
| D1 | **Dataset and tools** | SEC EDGAR only: XBRL company facts for figures, 10-K HTML chunks for text. Sharadar tools in source examples are replaced with company-facts tools | [ADR-0001](adr/0001-sec-edgar-dataset.md) |
| D5 | **Reuse rights** | All four source projects were developed under GraphAware rights: code may be copied, then adapted for teaching; never imported at run time | [ADR-0002](adr/0002-source-reuse.md) |
| D1a | **Company set and years** | Walmart, Home Depot, Tesla (learning); Microsoft, NVIDIA (held-out). Annual facts FY2016–FY2025; 10-K text FY2023–FY2025 | [ADR-0003](adr/0003-dataset-scope-delivery-embeddings.md) |
| D1b | **How the dataset reaches learners** | `build_dataset.py fetch` (EDGAR → `data/processed/`) and `load` (offline → Neo4j); `data/processed/` ships with the course | [ADR-0003](adr/0003-dataset-scope-delivery-embeddings.md) |
| D1c | **Embeddings** | Local ONNX via `fastembed`, `BAAI/bge-small-en-v1.5` (384 dims); chunks ≤ ~450 tokens | [ADR-0003](adr/0003-dataset-scope-delivery-embeddings.md) |
| D6 | **"ReAct, advanced with tool calls extended"** | Means the **strategy / execute / evaluate** split with growing knowledge (`[S2.5]`, `[S2.6]`, `[S2.7]`). Tool steps as structured output (`[S2.8]`) become an optional extension | this table |

### Adopted provisionally (recommendation applied in the skeleton, not yet confirmed)

| ID | Decision | Applied | Alternative |
|---|---|---|---|
| D2 | **Is Neo4j required?** | Required (Docker / Aura free), as in the previous course; segment 5 traces need it | optional, with LangGraph `Store` + SQLite fallback |
| D3 | **LLM provider** | Multi-provider factory in `clients.py`: OpenAI, Azure OpenAI, Anthropic, Ollama, chosen by `LLM_PROVIDER` | Azure OpenAI only |
| D4 | **Sync or async nodes** | Sync everywhere except the v3 fan-out in segment 4 (`asyncio.gather` next to `Send`) | async throughout (as in MIR) |
| D7 | **Delivery format** | Live 3-hour workshop; Marp slides with the "Beyond GraphRAG" theme (copied into `slides/`) | recorded modules |
| D8 | **Fan-out in segment 4** | Teach both in-node fan-out and `Send`; the reference keeps in-node because of the shared call budget | `Send` only |

### Open

| ID | Decision | Suggested |
|---|---|---|
| D1d | Is `data/processed/` committed or a release asset? | Decide once its size is measured (estimate ~15 MB raw) |
| D9 | Does `docs/` ship in the learner repository? | The previous course git-ignored it. Here it is tracked for now; `SOURCE_MAP.md` contains local paths, so decide before publishing |

---

## Module 0 — Repository skeleton 🚧

- [x] `pyproject.toml` (Poetry, Python ≥ 3.11, LangGraph 1.2, LangChain 1.x, provider packages,
      `langchain-neo4j`, `neo4j`, `pydantic-settings`, `requests`, `beautifulsoup4`), lock file,
      `.env.example`, `.gitignore`, `ruff`, `pytest` with an `e2e` marker (deselected by default)
- [x] `src/agentic_patterns/config.py` and `clients.py` (multi-provider `build_llm` / `get_llm`
      per D3, cached Neo4j driver); `tests/unit/test_clients.py`
- [x] Subpackages `edgar`, `common`, `m1_workflow` … `m5_memory` (docstrings only)
- [x] `slides/` copied from "Beyond GraphRAG" (theme, `_template.md`, `SLIDES_GUIDE.md`,
      `CLAUDE.md`, `.marprc.yml`), course name and footer changed
- [x] `.venv` created, `poetry install` clean, unit tests and ruff pass
- [x] Settle D1a, D1b, D1c ([ADR-0003](adr/0003-dataset-scope-delivery-embeddings.md))
- [ ] `agentic_patterns/edgar/`: port graphrag-benchmark `services/edgar/` (client, rate limiter,
      cache, CIK resolution, submissions, company facts), with its fixture-based unit tests
      (`grb` `tests/test_edgar_*.py`, `tests/edgar_fakes.py`) and one `e2e` connectivity test
- [ ] 10-K HTML → Item-tagged chunks (≤ ~450 bge-small tokens) → Neo4j (simplified port of `grb`
      `services/document_service.py` and `document_items.py`); schema bootstrap
- [ ] `scripts/build_dataset.py`: `fetch` (EDGAR → `data/processed/`: chunks JSONL, annual facts)
      and `load` (offline → Neo4j, `fastembed` embeddings, vector index sized from the model); ship
      `data/processed/` (D1a/D1b/D1c, ADR-0003)
- [ ] `agentic_patterns/common/tools.py`: the shared tool set (semantic and fulltext search,
      section/page fetch, company facts by concept and year, concept search), docstrings as the
      only tool prompt `[S2.3]`
- [ ] A fixed question set (5–6 questions: single fact, multi-hop, multi-year, unanswerable) used
      by every module

## Module 1 — Fixed workflow ⬜

- [ ] `m1_workflow/baseline.py`: four functions `[S1.1]`
- [ ] `m1_workflow/graph.py`: the same as a `StateGraph`, conditional skip on empty retrieval
- [ ] Demo of the two state gotchas `[S1.4]`
- [ ] `notebooks/module_01_workflow.ipynb`; `slides/modules/module_01_workflow.md`

## Module 2 — ReAct ⬜

- [ ] `m2_react/prebuilt.py`: `create_agent` `[S2.1]`
- [ ] `m2_react/loop.py`: hand-written loop, guards added one by one `[S2.2]`
- [ ] `m2_react/dynamic_tools.py`: tools from a JSON catalogue `[S2.4]`
- [ ] `m2_react/extended/`: `state.py`, `nodes.py`, `graph.py`, `prompts.py`: strategy / execute /
      evaluate / answer `[S2.5]`, thinking template and attempt log `[S2.6]`, grader with the tool
      catalogue `[S2.7]`
- [ ] *(optional extension)* `m2_react/structured_steps.py`: tool steps as structured output `[S2.8]`
- [ ] Unit tests: routing functions, duplicate detection
- [ ] Notebook comparing 2a vs 2b on the question set (rounds, context size, answers)

## Module 3 — Reflection ⬜

- [ ] `m3_reflection/two_pass.py`: generate + review, merged in Python `[S3.1]`
- [ ] `m3_reflection/verdict.py`: `ReviewVerdict` (decision field last), `route_review` pure
      function with budget rules `[S3.3]`, `[S3.4]`
- [ ] Reviewer and router added to the Module 2 extended agent; three-way grading `[S3.2]`
- [ ] `m3_reflection/guard.py`: simplified numeric guard producing a `problem` `[S3.5]`
- [ ] Unit tests for `route_review` (every action × budget left / exhausted)

## Module 4 — Plan-and-execute ⬜

- [ ] `m4_plan_execute/v1_tutorial.py` `[S4.1]`
- [ ] `m4_plan_execute/v2_curated.py`: `PlanStep`, flat `Act`, knowledge, replan feedback `[S4.2]`
- [ ] `m4_plan_execute/v3_split/`: planner, `validate_plan`, waves, per-sub-question ReAct loop,
      extract, answer, reflect, `CallCounter.spend(reserve)` `[S4.3]`, `[S4.4]`; company-facts
      tools in place of the Sharadar tools (ADR-0001)
- [ ] `Send`-based variant of the fan-out (D8)
- [ ] Unit tests: `validate_plan` corrections, `_waves`, budget reserve
- [ ] Overview slide for the scaled design `[S4.5]`

## Module 5 — Memory ⬜

- [ ] Working memory: reducer, knowledge, a small evidence ledger with handles `[S5.1]`
- [ ] Thread memory: `InMemorySaver`, `interrupt()` and `Command(resume=...)`, one-node vs two-node
      version `[S5.2]`
- [ ] Episodic memory: reduced trace schema in Neo4j, writer called from every node, five audit
      queries `[S5.3]`; build-vs-adopt slide `[S5.4]`
- [ ] Procedural memory: curate graph (reflector → curator → operations) and guidance graph
      (classify → extract with source ids) on LangGraph `Store`, then on Neo4j `[S5.5]`
- [ ] Evaluation notebook: guidance off vs on over the question set; slide with the original
      result `[S5.6]`

## Module 6 — Wrap-up ⬜

- [ ] Pattern decision tree slide; per-pattern checklist

## Course packaging ⬜

- [ ] Packt brief final ([COURSE_BRIEF.md](COURSE_BRIEF.md)): title, subtitle, bio
- [ ] README setup guide (as in "Beyond GraphRAG")
- [ ] Dry run of the full 3 hours; cut list if over time
