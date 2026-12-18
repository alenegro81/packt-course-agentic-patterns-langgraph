# Status

**Last updated:** 2026-12-18 · **Current module:** Module 5 reworked (ADR-0009 amended); Modules 1-5 done; slides and timing deferred to the course-wide pass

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

- 2026-11-19: Module 2 code (commit `8c3608d`). Design reviewed and approved first;
  decisions D13-D15 in PLAN.md, ADR-0006. `common/tools.py` (5 tools, `content_and_artifact`,
  notes instead of exceptions, readable refs), `retrieval.py` (+ fulltext, section reading,
  `ref`), `common/analysis.py` and `common/answers.py` moved out of the Module 1 notebook (which
  now imports them and shows them with `show_source`; re-run live, all six statuses as expected),
  `common/metering.py`. `m2_react/loop.py` (2a), `dynamic_tools.py` + `cypher_tools.json`,
  `extended/` (2b). 211 unit tests pass; ruff clean. Live smoke run on Azure OpenAI
  `gpt-5.4-mini`: 2b's status right on all six questions, 2a's answers right on all six.
  `SOURCE_MAP.md` paths for `[S2.6]` and `[S5.3]` fixed (the `grb` files moved).

- 2026-11-19: Module 2 notebook `notebooks/module_02_react.ipynb`,
  run end to end on Azure OpenAI `gpt-5.4-mini`. Findings while writing it:
  - On these questions 2a never loops with `gpt-5.4-mini`, even on a multi-part question (3
    rounds, under 6,500 input tokens); `gpt-oss:20b` took 5 rounds on q4. The notebook measures
    2a's per-call growth (2.5) and frames 2b as buying **control, not tokens** (2.8): at this
    scale 2b costs more calls and more total tokens; its per-call input does not grow with rounds.
  - `gpt-oss:20b` on Ollama answered the grader with a *tool call* (the catalogue in its prompt
    read as callable tools). Grader prompt now says the tools are described "for your judgement
    only (you cannot call them)"; parses again. It still returned an unparsable grade now and
    then, so the notebook wires `RetryPolicy` on the structured-output nodes (analyse, evaluate,
    answer). `gpt-oss:20b` also once judged q1 out of scope in `analyse`.
  - The loop's unguarded failure is shown with a scripted model (`GenericFakeChatModel` that
    repeats a call): deterministic, no cost. Each scripted turn must be a new `AIMessage`, or
    `add_messages` replaces it by id.
  - `notebook.show_messages` added (one line per message).

- 2026-11-25: Module 3 (Reflection). Design reviewed and approved first; D16 in PLAN.md,
  ADR-0007 (with amendments from the live runs). `m3_reflection/`: `two_pass.py` (q2 risks, call
  A + "what did the list miss?", merge, reference backstop), `verdict.py` (`ReviewVerdict`,
  `Routing`, `route_review`), `guard.py` (numeric guard: recomputes ratios, changes, sums and
  differences of cited facts; the problem names the closest supported value), `nodes.py`
  (`check`, `review`), `prompts.py`, `state.py`. One Module 2 change: `build_answer_message`
  appends `answer_feedback`. 261 unit tests pass; ruff clean. Notebook
  `notebooks/module_03_reflection.ipynb` (3.0-3.6, 38 cells) runs end to end on Azure OpenAI
  `gpt-5.4-mini`; the six statuses as expected in the last run. Findings while running it:
  - The wrong q3 ratios come from the **2b grader**, which does arithmetic in the knowledge
    ("3.84x", "5.84x"); the answer copies them. The guard catches them because it checks the tool
    results. The grader also puts tool calls in square brackets (`[find_concepts: WMT, net
    income]`), which the answer sometimes cites. Instructor's decision: Module 2 stays as is, the
    Module 3 notebook teaches it; a run may end q3 `insufficient_evidence`.
  - Feedback must say what would be right: with "does not match" alone the retry wrote "3.84x";
    then it wrote "not 3.84x" (fixed by "do not mention the rejected figures").
  - Pass B of the two-pass example adds one to five risks, some of them rewordings; pass A
    over-listed (29 items, off topic) until both prompts were tied to the topic.
  - The reviewer once chose `accept_partial` on an insufficient draft (forbidden by its prompt);
    `route_review` kept it insufficient.

- 2026-11-27: Module 4 code (Plan-and-execute). Design reviewed and approved first; D17 and D4
  (confirmed: synchronous throughout) in PLAN.md, ADR-0008. `m4_plan_execute/v1_tutorial.py`,
  `v2_curated.py` (`next_after_replan`, step and replan budgets), `v3_split/` (`plan`:
  `validate_plan`, `waves`; `budget`: `PlanBudget`, `CallCounter`, `downstream_reserve`;
  `execute`: a plain-Python loop per sub-question in a `ContextThreadPoolExecutor`; `extract`:
  no call for figures, verified facts for passages; `nodes`: `analyse`, `plan`, `answer`,
  `review` charged to the counter; `send`: the `Send` variant). Changes to earlier modules:
  `guard.unverified_figures(..., derived=)`, `MODULE_4_TOOLS` / `MODULE_4_STRATEGY_PROMPT` (=
  Module 2's), q7 (`dependent`) in the question set, `FakeLLM.batch`. 310 unit tests pass;
  ruff clean. Live smoke run on Azure OpenAI `gpt-5.4-mini`:
  - v3: expected status on q1-q7; 6-11 calls per question, 23 with an answer and a retrieval
    retry; counter and `CallMeter` agree. `max_llm_calls` set to 30 from these runs.
  - v2 answered q7 in 11 calls and named the $3.3 billion opioid charges (one run). v1 ended q7 with its remaining plan as the `Response`: the Union parsed on
    Azure, the model confused the branches. Good material for the v1 → v2 step.
  - The `Send` variant runs q7 in two waves (`[['s1'], ['s2']]`).
  Findings while running it:
  - A plain `ThreadPoolExecutor` hid the loops' calls from `CallMeter` (6 counted of 11): it
    does not copy context variables. Fixed with `ContextThreadPoolExecutor`; worth a sentence in
    the notebook (tracing loses them too).
  - The dependent q7 sub-question read the FY2025 10-K when the planner gave it all three years:
    the planner now leaves `fiscal_years` empty when the year is what it depends on, and the
    executor prompt says to take company and year from the dependency's result. Still 1 run in
    4 the planner guesses a year; the reviewer's retrieval retry recovers to `partial`.
  - The planner split "find the concept" and "get the figures" into two dependent
    sub-questions (q6); the prompt now says they are one.
  - Table figures written without a scale word (Item 8, "in millions") fail the guard once the
    answer adds "million"; the answer retry drops them. Known guard limitation (ADR-0007).

- 2026-11-27: Module 4 notebook (`notebooks/module_04_plan_execute.ipynb`, 66 cells, §4.0-§4.8),
  run end to end three times on Azure OpenAI `gpt-5.4-mini` (about 3 minutes per run). v3 is
  run node by node on q7, then wired; the reserve is shown with a scripted model (no cost);
  `[S4.5]` is markdown only (§4.7). Saved without outputs, like Modules 1-3. Changes to the
  code found while running it:
  - `v3_split.nodes.route` (untyped): Module 2's `route` is hinted `ExtendedState`, LangGraph
    adds that schema's channels, and the graph fails to build (`attempts` clashes). Unit test
    added (311 in all).
  - Planner prompt: the concept-lookup split came back on q3 and q6 (2 plans in 7), leaving the
    answer `partial`; once, on q7, the planner hedged with one conditional sub-question per
    candidate year (4 sub-questions, 19 calls, `partial`). Two rules added (every sub-question
    asks for something the answer will state; one dependent sub-question, never one per possible
    result); 34 of 34 plans as intended afterwards. ADR-0008 consequences updated.
  - The streamed v2 run uses `stream`, not `astream`: synchronous throughout (D4).
  Last run: v3 expected status on q1-q7 (6-11 calls; the guard caught q3's "3.8x" and the
  answer retry fixed it; q7 answered with the opioid charges in 11 calls); v2 answered q7 in
  11 calls; v1 answered q7 in 5 to 9 calls across runs, and returned its plan once (run 1);
  reserve off 20/20 calls spent, on 12/20; `Send` two waves, 8 calls.

- 2026-11-28: Modules 1 and 3 re-run in full with q7 in the question set (Azure OpenAI
  `gpt-5.4-mini`; no errors; Module 2 does not loop over the set). Every question has its expected
  status in both. Module 3's agent answers q7 in 11 calls (4 rounds). Module 1's one-shot
  workflow also says `answered` on q7, but it searched all three years before knowing the year
  and answered the second part from the FY2024 10-K: `check_evidence` checks that evidence
  exists, not that it is the right evidence. Module 1 §1.4 now prints q7 and says so, pointing
  at Module 4; "six questions" became seven in Modules 1 and 3.
- 2026-11-28: no `async` left in the course (D4): Module 1 §1.4 streams with `stream` (the
  `astream` / top-level `await` demo and its recap row removed; re-run, no errors);
  COURSE_OUTLINE updated. Module 4's intro rewritten: Module 3's agent already answers q7, so
  plan-and-execute is motivated by control (the plan as data, parallel work, one job per call,
  verification per part, one budget), not by ReAct failing.
  §4.8 now compares four agents on q7: Module 3's agent (wired as in §3.5, in a given cell) and
  v1, v2, v3. Two runs, no errors: Module 3 9-11 calls, v1 5-9, v2 11, v3 11-16; every agent
  finds the year, the opioid charges come and go in all of them.

- 2026-11-28: Module 5 (Agentic memory). Scope changed and design reviewed first (ADR-0009):
  `neo4j-agent-memory` 0.8.0 is the main implementation of the decision trace and of entity
  memory; skill distillation (procedural memory) is out for now; the traced agent is Module 2's
  extended ReAct. PLAN, OUTLINE, BRIEF and CLAUDE.md updated. Code in `m5_memory/`: `port`
  (`MemoryPort`, the only importer of the library: sync over a background event loop,
  `backend="bolt"` explicit, our edges `RETRIEVED` / `CITED` / `TOUCHED` / `MENTIONS {source:
  'analysis'}`, `adopt_companies` / `unadopt_companies` / `clear`, trace writes logged not
  raised), `providers` (LangChain model and fastembed behind the library's protocols, so
  `CallMeter` counts the library's calls), `trace` (`describe`, `outcome_of_run`, `run_traced`
  over `stream_mode=["updates", "values"]`, with `resume=`), `thread` (`clarify` /
  `await_user` vs `clarify_and_wait`, `thread_checkpointer`), `queries` (audit queries and two
  Browser graph views). `CallRecord.refs` added in Module 2 and Module 4 v3. 338 unit tests pass,
  2 new e2e tests pass against the course Neo4j; ruff clean. Notebook
  `module_05_memory.ipynb` (56 cells, §5.0-§5.8) run end to end on Azure OpenAI `gpt-5.4-mini`,
  no errors; saved without outputs. Findings while building it:
  - The library's `business` ontology labels every extracted company `:Company` (subsidiaries
    and competitors mixed into the course's five), also with subtypes off: `poleo` instead.
  - A message gets either extraction or explicit mentions, not both; the library's
    `touched_entities` matches by name and type (a duplicate Walmart before adoption): the port
    writes those edges by ticker.
  - Extraction errors worth showing (in the notebook): citation handles become entities
    (`NVDA FY2023 Revenues`), `MSFT` and Microsoft split, resolution merged "fiscal 2024" into
    an existing "fiscal 2025" and proposes `SAME_AS` for "Walmart U.S." → Walmart.
  - One node vs two on resume: 7 vs 6 model calls (the clarifying question generated twice).
  - LangGraph blocks deserialising unregistered types from a checkpoint (`QueryAnalysis`, then
    `ReportedFact` in `get_state_history`): `thread_checkpointer` registers them.
  - Library calls: one extraction per message, 14 calls for the seven questions and answers.

- 2026-12-14: **Module 4 reduced** (D17', ADR-0010, supersedes most of ADR-0008), after a
  discussion with the instructor: the course is long to present, and Module 4 was the largest.
  We checked the LangGraph tutorial (commit `23961cf`): its replanner is the planner's prompt
  plus the steps done and rewrites the remaining plan every step (`Union[Response, Plan]`).
  - v1 `v1_fixed_plan.py` (was `v1_tutorial.py`): plan once, the executor runs the step at a
    cursor (and sees the results so far), a checker with its own prompt returns `Check(...,
    decision: continue | answer)`; Python advances the cursor (`next_after_check`).
  - v2: `Act(knowledge, answer, feedback, decision)`; `continue` advances the cursor, the model
    no longer returns steps; `open_moves` + `next_after_replan`; the message lists the open moves.
  - v3 `v3_subquestions.py` (replaces `v3_split/`, 970 lines → 380): `plan → sub_agent × N
    (Send) → join → plan | END`. The planner proposes the scope fields of `QueryAnalysis` and
    Python applies Module 1's rule (`scope_problem`), so q5 costs one call; sub-questions are
    plain strings, no dependencies (a dependent part is the next round's); Module 3's agent per
    sub-question; a joiner that answers in the same call or replans with `missing`; 2 rounds,
    4 sub-questions; `final_status` from the coverage and the sub-agents' statuses. No final
    checker in code: §4.5 recommends Module 3's guard over every sub-agent's evidence.
  - `build_reflecting` / `PARSE_RETRY` moved to `m3_reflection/graph.py` (Module 3 §3.5 and
    Module 4 import it); `common.answers.out_of_scope_answer`. Module 4 tests rewritten (49),
    one test for `build_reflecting`: 338 unit tests pass; ruff clean.
  - Notebook rewritten: §4.0-§4.6, 43 cells (was 67), run end to end on Azure OpenAI
    `gpt-5.4-mini` (about 5 minutes); saved without outputs. COURSE_OUTLINE, COURSE_BRIEF,
    SOURCE_MAP, PLAN and CLAUDE.md updated.
  Findings while running it (four smoke runs and the notebook run):
  - The planner still writes q7's dependent part in round 1 about half the time ("the 10-K of
    the year with the lowest net income", or all three years' 10-Ks), despite the prompt rule
    added for it; q7 then costs 13-27 calls instead of a clean two rounds. Every run answered q7.
  - The joiner replanned q6 (a year outside the data) until its prompt said that data outside
    the dataset's years is not missing; since then q6 ends in one round, 6-8 calls.
  - q4 ended `partial` once: the Home Depot sub-agent's answer failed Module 3's check (a tool
    call cited in square brackets, the known 2b grader habit); the joiner replanned, the planner
    re-asked the same sub-question, `validate_plan` dropped it as already asked. Open choice:
    allow one retry of a sub-question that ended `insufficient_evidence`.
  - A sub-answer `partial` with the joiner's coverage `full` ends `answered` (q2 once):
    `final_status` trusts the joiner's coverage over a round-1 sub-status, so that a part found in
    round 2 can complete it.
  - Costs: one sub-question 6-7 calls, two 18-19; v1 9 and v2 11-12 on q7; Module 3's agent 11.
  - The first `jupyter nbconvert --execute` of the notebook hung for 40 minutes at 5 s of CPU
    (cause not found); a cell-by-cell run with `nbclient` and a per-cell timeout ran it in 5
    minutes.

- 2026-12-15: **v3 retries a sub-question that found nothing, once** (instructor's decision,
  ADR-0010 amended). `retryable` (pure) lists the sub-questions asked once that ended
  `insufficient_evidence`; `validate_plan(..., retry=)` keeps such a repeat (note "retry of a
  sub-question that found nothing") and still drops any other; the planner's round-2 message says
  it may ask one once more. 3 unit tests (340 in all). Live: q4 answered in one round once; in
  another run the Home Depot sub-question failed twice (round 2 reworded it, so the planner, not
  the rule, made the retry) and ended `partial` in 25 calls; q6 still one round, 6 calls; q7
  answered. Notebook §4.3 shows the retry case of `validate_plan`, §4.4's q4 note updated (the
  changed cells run; the notebook was not re-run in full).

- 2026-12-18: **Module 5 reworked into three ideas** (instructor's decision, ADR-0009 amended):
  the clarification turn did not work as the way into thread memory.
  - **State** (5.1): no new example; Module 2's extended agent streamed on q4
    (`["updates", "values"]`), one row per node (keys written, attempt log, evidence, knowledge
    length, `next`); `analyse` called by hand.
  - **Checkpointer** (5.2): new `m5_memory/conversation.py`, `ConversationState {messages,
    question, status}`, `rewrite` (a follow-up made to stand alone from the last 6 messages; no
    call on a thread's first message) → `research(state, *, run)` (the agent, fresh state each
    turn). Checked first: an agent invoked inside a node of a checkpointed graph is checkpointed
    per invocation under its own namespace, so `thread_checkpointer()` (now in `conversation.py`)
    still registers the course types. Demo: Walmart then "And Home Depot's?" on one thread; the
    snapshot history; a vague question declined, then resolved by the next turn ("Walmart").
  - **Agentic memory** (5.3-5.7): port, trace (now on q4, "the update stream written down"),
    four audit queries, entities; 5.7 reuse described, not built; exercise 5.8 traces a two-turn
    conversation (`run_traced` as the `research` node's `run`).
  - Deleted: `thread.py` (clarification nodes), `run_traced(resume=)`, `interrupt_text`, the
    `awaiting_user` outcome, and their tests. 336 unit tests pass; ruff clean.
  - Notebook 62 cells (§5.0-§5.9), run end to end on Azure OpenAI `gpt-5.4-mini` (about 2.5
    minutes), no errors; saved without outputs. q4 answered in 6 calls; follow-up turns 7 calls
    (1 rewrite + 6); the declined turn 1 call. The batch: q7 `partial` once (variance). The trace
    stores the rewritten question as the user's message: the notebook says so after the exercise.
  - Found: the course database still held 7 traces from an earlier session (companies already
    adopted); the clean-up cell removed them (244 nodes).

## Next session: start here

Module 4, open choice from the 2026-12-14 runs (ask the instructor): whether to push the planner
harder on q7's dependency (another prompt rule, or accept the variance and teach it, as the
notebook does now). The Home Depot capex sub-question can fail Module 3's check twice in a row
(a tool call cited in square brackets: the 2b grader habit Module 3 teaches, kept on purpose). Then Module 6 (Wrap-up): the pattern decision tree and the per-pattern checklist
(PLAN.md), and the course-wide pass: slides and timing for Modules 1-5.

Open for Module 5, when we come back to it: trace plan-and-execute v3 (each sub-agent is the
Module 2 agent Module 5 already traces, plus Module 3's nodes; ADR-0009, decision 3, ADR-0010);
skill distillation from the traces (`[S5.5]`); an optional GLiNER / spaCy extraction cell.

Deferred to the course-wide pass: Modules 1-5 slides and timing (including Module 4's comparison
table and v3 diagram); the `gpt-oss:20b` run of every notebook. Still open: review ADR-0004
(proposed); settle D1d (13 MB).

## Provisional decisions to confirm

D2 (Neo4j required), D3 (multi-provider), D7 (live workshop, Marp), D8 (fan-out both ways:
implemented, the in-node version is the reference). Applied in the skeleton; easy to change while
no module code depends on them.
