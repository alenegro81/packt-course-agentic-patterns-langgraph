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
| D10 | **Fiscal-year naming** (2026-11-18) | As each company names its years (Home Depot's year to 2025-02-02 is FY2024); the EDGAR layer keeps calendar naming and the dataset converts | [ADR-0005](adr/0005-fiscal-years-as-companies-name-them.md) |
| D11 | **Out-of-scope status** (2026-11-18) | A fourth honest status, `out_of_scope`, for companies or questions the course data does not cover; decided before retrieval | CLAUDE.md conventions |
| D12 | **Where `Send` is introduced** (2026-11-18) | Module 1 §1.4 (one search per company); Module 4 builds on it (D8) | this table |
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
| D1d | Is `data/processed/` committed or a release asset? | Measured: 13 MB (chunks 5.8 MB, facts 6.8 MB) |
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
- [x] `agentic_patterns/edgar/`: port graphrag-benchmark `services/edgar/` (client, rate limiter,
      cache, CIK resolution, submissions, company facts, inline-XBRL clean-up), with its
      fixture-based unit tests (`grb` `tests/test_edgar_*.py`, `tests/edgar_fakes.py`) and live
      `e2e` checks (`tests/e2e/test_edgar_e2e.py`, 8 pass)
- [x] 10-K HTML → Item sections → chunks ≤ 450 bge-small tokens: a simple chunker
      (`dataset/chunking.py`), not a port of the `grb` chunker; graph schema and indexes
      ([ADR-0004](adr/0004-course-graph-schema-and-chunking.md), proposed)
- [x] `scripts/build_dataset.py` `fetch` / `load` (`dataset/fetch.py`, `dataset/load.py`),
      `fastembed` embeddings (`embeddings.py`), vector index sized from the model
- [x] Run `fetch` and `load` (2026-10-31; rebuilt 2026-11-18 with company year naming,
      ADR-0005): 15 filings, 357 sections, 3,131 chunks, 957 concepts, 12,334 facts;
      `data/processed/` is 13 MB (fetch ~20 s, load ~105 s)
- [ ] Settle D1d (13 MB measured) and ship `data/processed/`
- [x] `common/retrieval.py`: filtered vector search, `dedupe_chunks`, `find_concepts` (known
      line items first, fulltext for the rest), `get_facts`; unit tests with a fake runner
- [ ] `agentic_patterns/common/tools.py`: the shared tool set (semantic and fulltext search,
      section/page fetch, company facts by concept and year, concept search), docstrings as the
      only tool prompt `[S2.3]`
- [x] Fixed question set `common/questions.py` (q1 figure, q2 text, q3 multi-year, q4
      comparison, q5 out of scope, q6 unanswerable) with expected answers from the dataset; to
      refine as modules need

## Module 1 — Fixed workflow 🚧

Graph composition lives in the notebook; `src/` holds only reusable utilities (instructor's
decision, 2026-10-31). `m1_workflow/` stays empty for now.

- [x] `notebooks/module_01_workflow.ipynb` §1.0 setup: library versions, `check_setup()`
      (LLM, Neo4j, course graph, EDGAR), the classes table, a first look at the course graph
- [x] §1.1 hello world (`START → call_llm → END`, `invoke`, `stream`), pitfall 1 (undeclared keys)
      `[S1.4]`
- [x] §1.2 conditional edges: deterministic triage, then LLM triage with structured output and
      `next` `[S1.3]`, `[S1.5]`; pitfall 2 (writes in a router) `[S1.4]`
- [x] §1.3 non-LLM nodes: company snapshot (EDGAR API + Neo4j in parallel, reducer,
      `RetryPolicy`, `partial`); pitfall 3 (parallel writes without a reducer)
- [x] Whole notebook run live (Neo4j, EDGAR, Ollama `gpt-oss:20b`), 2026-10-31
- [x] Run on the workshop provider (Azure OpenAI `gpt-5.4-mini`), 2026-10-31
- [x] §1.4 one-shot RAG: baseline as four functions `[S1.1]` (fails on q4, runs q5), then the
      graph (analyse → `Send` per company to `search_text` / `lookup_facts` → `check_evidence` →
      generate / insufficient / decline), `astream`, `recursion_limit`; exercise (3-node
      baseline graph) with solution; "when a graph is overkill" `[S1.6]`. All six questions end
      with their expected status on Azure OpenAI `gpt-5.4-mini` (2026-11-18)
- [ ] `slides/modules/module_01_workflow.md`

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
      queries `[S5.3]`
- [ ] Neo4j Agent Memory (`neo4j-agent-memory`, Neo4j Labs) tested against the hand-built memory,
      behind a thin port, with extraction and enrichment off `[S5.4]` (promised in the course
      brief; version to pin when implemented)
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
