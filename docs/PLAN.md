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
| D13 | **Where module code lives** (2026-11-19) | Reusable parts (state, schemas, prompts, nodes, routers, guards) in `src/`; graph wiring in the notebook, which shows imported code with `show_source`. Module 1's analysis and endings moved to `common/` | [ADR-0006](adr/0006-module-code-layout-and-tool-results.md) |
| D14 | **Tool results** (2026-11-19) | `content_and_artifact`: text for the model, `ToolResult` objects for the code; model mistakes come back as notes, never exceptions; readable refs as citation handles | [ADR-0006](adr/0006-module-code-layout-and-tool-results.md) |
| D15 | **Module 2 design** (2026-11-19) | 2a hand-written loop as a two-node LangGraph graph (what `create_agent` builds), extended in 2b; 2b starts with `common.analysis.analyse` (out of scope before retrieval); the grader sees this round's results plus the knowledge (not the cumulative chunks); budgets 2a 8 rounds, 2b 4 rounds, 4 calls per round | this table |
| D16 | **Module 3 design** (2026-11-25) | `answer → check → review` on the 2b graph; `ReviewVerdict` (5 actions, decision last) routed by pure `route_review`; guard recomputes ratios, changes, sums and differences of cited facts (domain-specific, accepted); shared answer-retry counter, 1 answer + 1 retrieval retry; 2b `answer` reused with `answer_feedback`; two-pass example on q2 risks | [ADR-0007](adr/0007-module-3-reviewer-guard-and-routing.md) |
| D17 | **Module 4 design** (2026-11-27) | v1 tutorial as is; v2 flat `Act` decided by pure `next_after_replan` with step and replan budgets; v3 `analyse → plan → execute → extract → answer → check → review`: `validate_plan`, dependency waves, a plain-Python loop per sub-question (duplicated from 2a for teaching), one `CallCounter` per question with `downstream_reserve`, extraction with no call for figures and verified facts for passages, targeted retrieval retry; `Send` variant for the fan-out; q7 (dependent) added | [ADR-0008](adr/0008-module-4-plan-execute-three-versions.md) |
| D17' | **Module 4 reduced** (2026-12-14, supersedes D17 except q7) | v1: plan once, a checker (`answer` / `continue`) and a cursor advanced by Python (`next_after_check`); v2: `Act` with a `decision` field, `continue` advances the cursor, `open_moves` + `next_after_replan`; v3 `plan → sub_agent × N (Send) → join → plan \| END`: the planner decides scope (Module 1's rule in `scope_problem`) and writes sub-questions with no dependencies, Module 3's agent per sub-question (`build_reflecting` moved to `m3_reflection/graph.py`), a joiner that answers in the same call or replans with what is missing; 2 rounds, 4 sub-questions; no final checker in code | [ADR-0010](adr/0010-module-4-reduced-checker-cursor-subquestion-agents.md) |
| D4 | **Sync or async nodes** (confirmed 2026-11-27) | Synchronous throughout, the v3 fan-out included (`Send` branches since ADR-0010); no `async` in the course | [ADR-0008](adr/0008-module-4-plan-execute-three-versions.md) |
| D6 | **"ReAct, advanced with tool calls extended"** | Means the **strategy / execute / evaluate** split with growing knowledge (`[S2.5]`, `[S2.6]`, `[S2.7]`). Tool steps as structured output (`[S2.8]`) become an optional extension | this table |

### Adopted provisionally (recommendation applied in the skeleton, not yet confirmed)

| ID | Decision | Applied | Alternative |
|---|---|---|---|
| D2 | **Is Neo4j required?** | Required (Docker / Aura free), as in the previous course; segment 5 traces need it | optional, with LangGraph `Store` + SQLite fallback |
| D3 | **LLM provider** | Multi-provider factory in `clients.py`: OpenAI, Azure OpenAI, Anthropic, Ollama, chosen by `LLM_PROVIDER` | Azure OpenAI only |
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
- [x] `agentic_patterns/common/tools.py`: `semantic_search`, `fulltext_search`, `read_section`,
      `find_concepts`, `get_figures`; docstrings as the only tool prompt `[S2.3]`;
      `MODULE_2_TOOLS` / `MODULE_2_STRATEGY_PROMPT`, `tool_catalogue` (ADR-0006)
- [x] `common/analysis.py` and `common/answers.py` (moved from the Module 1 notebook),
      `common/metering.py` (`CallMeter`: model calls and input tokens per run)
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
      generate / insufficient / decline), `stream` (`astream` removed 2026-11-28, D4), `recursion_limit`; exercise (3-node
      baseline graph) with solution; "when a graph is overkill" `[S1.6]`. All six questions end
      with their expected status on Azure OpenAI `gpt-5.4-mini` (2026-11-18)
- [ ] `slides/modules/module_01_workflow.md` (deferred to the course-wide pass)

## Module 2 — ReAct 🚧

Parts in `src/`, wiring in the notebook (D13, ADR-0006). `create_agent` `[S2.1]` is one call in
the notebook (no `prebuilt.py`); the 2b graph is wired there (no `extended/graph.py`).

- [x] `m2_react/loop.py`: 2a as a two-node graph (`call_model` ⇄ `run_tools`), guards in
      `screen_call` / `run_tools` (round cap, calls per round, duplicates, unknown tools, tool
      errors as text), `stopped_because` `[S2.2]`
- [x] `m2_react/dynamic_tools.py` + `cypher_tools.json`: four tools from a JSON catalogue, one
      pair with "use X instead" cross-references `[S2.4]`
- [x] `m2_react/extended/`: `state.py`, `prompts.py`, `nodes.py`: analyse → strategy / execute /
      evaluate ⇄ / answer `[S2.5]`, thinking template and attempt log `[S2.6]`, grader with the
      tool catalogue (`build_grader_prompt(None)` for the demo without it) `[S2.7]`
- [x] Unit tests: guards, routers, `next_after_grade`, `execute` dedup, prompts, dynamic tools
- [x] Live smoke run, Azure OpenAI `gpt-5.4-mini` (2026-11-19): 2b gets the expected status on
      all six questions; 2a answers all six correctly (no status, by design)
- [x] Notebook `module_02_react.ipynb` (2026-11-19): tools and artifacts (2.1), `create_agent`
      (2.2), the loop by hand, a scripted repeating model, the guards (2.3), the JSON catalogue
      with an exercise (2.4), context growth measured (2.5), 2b node by node and wired (2.6), the
      grader with and without the catalogue (2.7), 2a vs 2b on q2, q4, q6 and a multi-part
      question (2.8). Runs end to end on Azure OpenAI `gpt-5.4-mini`; ruff clean
- [ ] *(optional extension)* `m2_react/structured_steps.py`: tool steps as structured output `[S2.8]`
- [ ] `slides/modules/module_02_react.md` (deferred to the course-wide pass)

## Module 3 — Reflection 🚧

Same layout as Module 2 (D13): parts in `m3_reflection/`, wiring in the notebook; the extended
agent is rewired from the imported Module 2 nodes plus `check` and `review` (D16, ADR-0007).

- [x] Propose state, schemas and node signatures for review before writing code (approved
      2026-11-25)
- [x] `m3_reflection/two_pass.py`: list risks + "what did the list miss?", merged in Python, a
      reference backstop `[S3.1]` (no graph), on q2
- [x] `m3_reflection/verdict.py`: `ReviewVerdict` (decision field last), `route_review` pure
      function with budget rules `[S3.3]`, `[S3.4]`
- [x] `check` and `review` nodes (`m3_reflection/nodes.py`, `prompts.py`, `state.py`) added to the
      Module 2 extended agent; three-way grading shown as the stepping stone `[S3.2]`
- [x] `m3_reflection/guard.py`: numeric guard producing a `problem` that names each failing figure
      and the closest supported value `[S3.5]`; recomputes ratios, changes, sums and differences
      of cited facts (domain-specific, accepted)
- [x] Unit tests for `route_review` (every action × budget left / exhausted), the guard,
      `next_after_check`, the nodes and the two-pass merge (261 unit tests in all)
- [x] Notebook `module_03_reflection.ipynb` (3.0–3.6), run end to end on Azure OpenAI
      `gpt-5.4-mini` (2026-11-25)
- [ ] `slides/modules/module_03_reflection.md` (deferred to the course-wide pass)

## Module 4 — Plan-and-execute 🚧

Same layout as Modules 2-3 (D13): parts in `m4_plan_execute/`, wiring in the notebook (D17,
ADR-0008).

- [x] Propose states, schemas, `validate_plan`, waves, budget and reserve for review before
      writing code (approved 2026-11-27)
- [x] `m4_plan_execute/v1_tutorial.py` `[S4.1]` (replaced by `v1_fixed_plan.py`, ADR-0010)
- [x] `m4_plan_execute/v2_curated.py`: `PlanStep`, flat `Act`, knowledge, replan feedback,
      `next_after_replan` with step and replan budgets `[S4.2]`
- [x] `m4_plan_execute/v3_split/`: planner, `validate_plan`, waves, per-sub-question loop,
      extract (verified facts), answer, Module 3's check and reviewer, `CallCounter.spend(reserve)`
      `[S4.3]`, `[S4.4]`; the course tools are already the company-facts tools (`MODULE_4_TOOLS`)
- [x] `Send`-based variant of the fan-out (`v3_split/send.py`, D8)
- [x] Unit tests: `validate_plan` corrections, `waves`, counter and reserve, the loop's stops,
      `execute`, `verify_fact`, `extract`, the nodes, `next_after_replan`, the `Send` graph
      (49 tests; 310 in all)
- [x] q7 (dependent) in `common/questions.py`
- [x] Live smoke run, Azure OpenAI `gpt-5.4-mini` (2026-11-27): v3 gets the expected status on
      q1-q7; v2 answers q7; v1 ends q7 with its remaining plan as the response
- [x] Notebook `module_04_plan_execute.ipynb` (2026-11-27): §4.0-§4.8, run end to end on Azure
      OpenAI `gpt-5.4-mini`; `[S4.5]` as source only (§4.7)
- [ ] Overview slide for the scaled design `[S4.5]` (deferred to the course-wide pass)

Reduced 2026-12-14 (D17', ADR-0010): the module was the longest to present.

- [x] Discussed with the instructor and designs reviewed: v1 checker and cursor, v2 decision
      field and cursor, v3 sub-question agents and a joiner
- [x] `v1_fixed_plan.py` (`Check`, `next_after_check`), `v2_curated.py` (`Act.decision`,
      `open_moves`, `next_after_replan`), `v3_subquestions.py` (`LlmPlan`, `scope_problem`,
      `validate_plan`, `fan_out`, `sub_agent`, `JoinDecision`, `next_after_join`,
      `final_status`); `v3_split/` removed
- [x] `m3_reflection/graph.py` (`build_reflecting`, `PARSE_RETRY`), used by the Module 3 and 4
      notebooks; `common.answers.out_of_scope_answer`
- [x] Unit tests rewritten (49 in Module 4, one for `build_reflecting`)
- [x] Notebook rewritten: §4.0-§4.6, 43 cells (was §4.0-§4.8, 67 cells), run end to end on
      Azure OpenAI `gpt-5.4-mini` (2026-12-14)
- [x] One retry for a sub-question that ended `insufficient_evidence` (`retryable`,
      2026-12-15; ADR-0010 amended)
- [ ] Slides: the comparison table and v3's diagram (deferred to the course-wide pass)

## Module 5 — Memory 🚧

Scope changed (ADR-0009): `neo4j-agent-memory` is the main implementation of the trace and of
entity memory; skill distillation (procedural memory) is out for now.

- [x] Plan and design reviewed; decisions in [ADR-0009](adr/0009-module-5-memory-library-traces-and-entities.md)
- [x] Working memory: recap only (reducers, knowledge, attempt log from Modules 2-4) `[S5.1]`
- [x] Thread memory: `InMemorySaver`, `interrupt()` and `Command(resume=...)`; clarification turn,
      one-node vs two-node version `[S5.2]` (replaced 2026-12-18, below)
- [x] Rework (2026-12-18, ADR-0009 amended): three ideas. State shown on Module 2's agent streamed
      on q4 `[S5.1]`; thread memory as a conversation (`conversation.py`: `rewrite` → `research`,
      checkpointer, fresh agent state per turn) `[S5.2]`; clarification code deleted; trace on q4;
      reuse described (5.7); exercise: trace a two-turn conversation
- [x] `MemoryPort` over `neo4j-agent-memory==0.8.0` (sync, background loop, `MEMORY_API_KEY`
      guard); LLM and embedding providers over `get_llm()` and fastembed `[S5.4]`
- [x] Decision trace of the Module 2 extended ReAct: `run_traced` over the update stream,
      `describe` / `outcome_of_run` (pure, unit-tested), `RETRIEVED` / `CITED` edges, `refs` on
      `CallRecord`; audit queries `[S5.3]`, `[S5.4]`
- [x] Entity extraction: question and answer as messages, LLM extractor, `business` schema,
      explicit company mentions; `:Company` adopted as `:Entity` (reversible)
- [x] Notebook `module_05_memory.ipynb`; graph views in Neo4j Browser
- [ ] Later, maybe: trace plan-and-execute v3 with a sequential `execute`
- [ ] Out for now: procedural memory / playbooks `[S5.5]`; [S5.6] stays as the closing slide

## Module 6 — Wrap-up ⬜

- [ ] Pattern decision tree slide; per-pattern checklist

## Course-wide pass (after Module 6) ⬜

The instructor's order (2026-11-19): complete every module first; length, timing and slides are
decided once the full picture is clear.

- [ ] Per module: what is shown live, what is left to read, what is cut (Module 1: §1.0–§1.4
      over its 25 minutes; Module 2: 63 cells for 40 minutes)
- [ ] Slides for every module (`slides/modules/`; read `slides/CLAUDE.md` first)
- [ ] Every notebook run on the fallback provider (`gpt-oss:20b` on Ollama)

## Course packaging ⬜

- [ ] Packt brief final ([COURSE_BRIEF.md](COURSE_BRIEF.md)): title, subtitle, bio
- [ ] README setup guide (as in "Beyond GraphRAG")
- [ ] Dry run of the full 3 hours; cut list if over time
