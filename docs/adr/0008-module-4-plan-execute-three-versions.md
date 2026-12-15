# ADR 0008: Module 4: three plan-and-execute versions, one shared call budget, verified facts

- **Status:** superseded by ADR 0010 (decisions 1-4 and 6; decisions 5, 7 and 8 stay)
- **Date:** 2026-11-27
- **Module:** Module 4 (Plan-and-execute)

## Context

Module 4 shows plan-and-execute three ways (SOURCE_MAP [S4.1]-[S4.5]): the LangGraph tutorial
loop (nlq), the replanner as knowledge curator (nlq), and the split-call variant
(graphrag-benchmark's Sharadar analyst, hardened from MIR's interrogation subgraph, MIR
ADR-0052). The sources differ in ways the course has to settle:

- nlq v2 has no budget, and crashes when the replanner sets no move (`plan[0]` on an empty plan).
- The Sharadar analyst has no extraction step (its evidence is one structured fact per line);
  MIR extracts every sub-question with an LLM and verifies numbers verbatim.
- MIR fans out with `asyncio`; the analyst with a thread pool; D4 said "sync except the v3
  fan-out (`asyncio.gather`)".
- The analyst splits every multi-period question per period; the course's `get_figures` takes a
  list of years.
- None of the six course questions had a sub-question that depends on another's result.

## Decision

1. **Layout (D13):** `m4_plan_execute/v1_tutorial.py`, `v2_curated.py`, `v3_split/` (`plan`,
   `budget`, `execute`, `extract`, `nodes`, `prompts`, `state`, `send`); graphs wired in the
   notebook. `MODULE_4_TOOLS` / `MODULE_4_STRATEGY_PROMPT` are Module 2's set: the course tools
   already include the company-facts tools (`find_concepts`, `get_figures`), and the guard
   replaces Sharadar's compute tool (ADR-0007).
2. **v1 is the tutorial as is:** free-text steps, `Act(action: Response | Plan)`, `create_agent`
   executes step 1, no budget but `recursion_limit`, no status.
3. **v2 adds a budget and a decision in Python:** flat `Act` (`knowledge` first; `response`,
   `steps`, `replan_feedback`); `next_after_replan` (pure) takes response over replan_feedback
   over steps, enforces `max_steps=6` and `max_replans=1`, and stops with the knowledge when the
   budget is spent or no move was chosen. The replanner sees the knowledge and the last step's
   result, not every raw result. No status.
4. **v3:** `analyse → plan → execute → extract → answer → check → review`.
   - The planner runs once; `validate_plan` corrects ids, empty sub-questions, truncation,
     dangling and self dependencies, cycles and empty plans, with a note for each. `analyse`
     resolves companies and declines out-of-scope questions before planning.
   - **The plan follows the tools:** figures for one company over several years are one
     sub-question; text needs one per company and year; a sub-question whose year depends on
     another's result leaves `fiscal_years` empty.
   - **Execution:** one plain-Python tool loop per sub-question (the 2a loop, duplicated for
     teaching, reusing `screen_call` / `run_call` / `call_key`), in dependency `waves`, in a
     `ContextThreadPoolExecutor` (a plain `ThreadPoolExecutor` loses the run config: callbacks
     and tracing do not see the loops' calls). A dependent sees its dependencies' summaries and
     reported figures; a retried one sees its earlier refs and the reviewer's feedback.
   - **One `CallCounter` per question** (one compiled graph per question), lock-protected,
     charged by every model call including `analyse`. The loops spend with
     `downstream_reserve = n_extractions + 1 + answers_left + 1`. Refusals end honestly (a loop
     stops `llm_budget`; a refused answer is `insufficient_evidence`; a refused review lets the
     draft stand). `max_llm_calls=30`, set from the first measured runs.
   - **Extraction:** reported figures become facts with no model call; a sub-question with
     passages gets one call, and each proposed fact is kept only if its references exist among
     that sub-question's passages and every figure in it is stated there (Module 3's guard with
     `derived=False`). The answer sees the verified facts only.
   - `answer` is 2b's prompt; a sub-question with no verified fact makes the status partial at
     best. `check` is Module 3's node unchanged. `review` is Module 3's reviewer charged to the
     counter, with a targeted retrieval retry (`retry_targets`: the sub-questions without facts,
     or all of them).
5. **Synchronous throughout (D4 confirmed, amended):** no `async` anywhere in the course; the v3
   fan-out uses threads, so the counter needs a lock.
6. **`Send` variant (D8):** `dispatch` (pure router, one `Send` per ready sub-question) →
   `run_sub_question` → `collect` → `dispatch`; the counter stays a bound object and the reserve
   travels in each payload. The in-node version stays the reference.
7. **q7 added to the question set** (`dependent`): Walmart's lowest net income in FY2023-FY2025
   and what its 10-K for that year says drove the decrease.
8. **One change to earlier modules:** `guard.evidence_values` / `unverified_figures` take
   `derived=True` (default unchanged).

## Alternatives considered

- **Reuse the 2a graph as v3's executor** (a `spend` hook on `call_model`, the graph invoked per
  sub-question): less code, but the loop disappears from view; the instructor chose duplication.
- **`asyncio.gather` for the fan-out (D4 as first written):** async nodes everywhere downstream,
  and sync tools would run in threads anyway; harder to show live.
- **LLM extraction for every sub-question (MIR):** one call per figure-only sub-question for
  facts that are already atomic and verified.
- **Counter in the run config** (`configurable`) instead of one graph per question: one compiled
  graph for all questions, but the counter becomes invisible in the node signatures.

## Consequences

- Live (Azure OpenAI `gpt-5.4-mini`, 2026-11-27): v3 ends every question with its expected
  status (q1-q7); 6-11 calls per question, 23 with two retries; the counter and `CallMeter`
  agree. v2 answers q7 in 11 calls. v1 ended q7 with the remaining plan as its `Response` (the
  Union parsed; the model confused the branches). The `Send` variant runs q7 in two waves.
- On q7 the planner occasionally assigns a guessed year to the dependent sub-question; the
  reviewer's retrieval retry recovers to `partial`. The opioid charges reach the answer only
  when s2 finds the expense discussion (1 run in 4).
- Figures in passages written without a scale word (tables "in millions") fail the guard when
  the answer adds "million": the answer retry then drops them. Known guard limitation (ADR-0007).
- Notebook run (2026-11-27): the planner still split "find the concept" from "get the figures"
  on q3 and q6 (2 plans in 7); the concept sub-question yields no fact and the answer ends
  `partial`. Python cannot tell such a sub-question from a real one (treating it as covered
  when its dependents have facts would also pass a q7 whose figures failed), so the planner
  prompt states the rule twice: with its reason, and as "every sub-question asks for something
  the answer will state". 18 plans in 18 then split as intended.
- Once, the planner hedged on q7: one conditional sub-question per candidate year ("if fiscal
  2025 is the lowest..."), 4 sub-questions, 19 calls, `partial`. The prompt now asks for one
  dependent sub-question, never one per possible result (16 plans in 16 then as intended, 8
  of them q7). [S4.5]'s template refinement is the structural fix; the notebook says so.
- v3 has its own untyped `route`: LangGraph adds a router's TypedDict hint to the graph's
  channels, and Module 2's `route` (hinted `ExtendedState`) clashes on `attempts`.
- Adding q7 changes the shared question set that Modules 1-3 loop over: their notebooks now run
  seven questions.
