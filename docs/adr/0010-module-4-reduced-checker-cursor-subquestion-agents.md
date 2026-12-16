# ADR 0010: Module 4 reduced: a checker and a cursor in v1 and v2, sub-question agents and a joiner in v3

- **Status:** accepted
- **Date:** 2026-12-14
- **Module:** Module 4 (Plan-and-execute)
- **Supersedes:** ADR-0008, decisions 1-4 and 6 (synchronous throughout, q7 and the guard's `derived` flag stay)

## Context

The course takes a long time to present in full, and Module 4 was the largest module: three
versions, nine notebook sections, and a v3 of about 970 lines in eight files (`v3_split/`). On
review the instructor raised three problems:

- **v1:** the replanner did not have a role of its own. It is the LangGraph tutorial's: its prompt
  is the planner's prompt plus the steps done, it rewrites the remaining plan after every step,
  and it returns `Union[Response, Plan]`. We checked the tutorial (langgraph repository, commit
  `23961cf`, `docs/docs/tutorials/plan-and-execute/plan-and-execute.ipynb`): that is what it
  teaches. The plan moves on only because the model drops the step it has done, and the course's
  own run on q7 ended once with the remaining plan returned as the `Response`.
- **v2:** the replanner's `continue` move still returned the remaining steps, so it rewrote the
  plan just like v1.
- **v3:** the plan should be sub-questions, each answered by the agent the course has already
  built (Module 3's: strategy, execute, grader, answer, check, review), in parallel; then a
  component that waits for the answers, builds the knowledge, and decides whether the question
  can be answered or the planner must look for what is missing. This is LLMCompiler's joiner
  (the LangGraph tutorial's `JoinOutputs`: `thought`, then `FinalResponse | Replan(feedback)`),
  and the sub-question graph of graphrag-benchmark's advanced question answering ([S4.5]).

## Decision

1. **v1, `v1_fixed_plan.py` (was `v1_tutorial.py`):** plan once (the tutorial's planner prompt),
   execute the step at a `cursor` with `create_agent` (it sees the plan and the results so far,
   because a later step may need an earlier result), then a **checker** with its own prompt
   returns a flat `Check(reasoning, answer, decision: continue | answer)`. It never changes the
   plan; Python advances the cursor, so the plan's length bounds the run. After the last step the
   message tells the checker it must answer; if it does not, the run ends with the raw results
   and no further call (`next_after_check`, pure). The tutorial's rewrite-every-step replanner is
   one sentence in the notebook.
2. **v2:** `Act(knowledge, answer, feedback, decision: answer | continue | replan)`, the decision
   last. `continue` advances the cursor; the model returns no steps. `open_moves` (pure) lists the
   moves the step and replan budgets leave open, and the replanner's message names only those;
   `next_after_replan` (pure) refuses a closed move: a refused replan continues the plan if it
   can, and any other refusal stops with the knowledge, no call.
3. **v3, `v3_subquestions.py` (one file, replaces `v3_split/`):**
   `plan ─fan_out→ sub_agent × N (Send) → join → plan | END`.
   - **The planner decides scope first and replaces `analyse`** (one call saved). `LlmPlan` has
     `reasoning`, `companies`, `in_annual_report` and `sub_questions: list[str]` (last). Python
     applies `common.analysis`'s rule to the scope fields (`scope_problem`), in round 1 only:
     out of scope ends the run with `common.answers.out_of_scope_answer`, before any retrieval.
     The model's own "cannot be answered" is not trusted alone: it would decline q6 (years
     outside the data) as out of scope, where the honest status is `insufficient_evidence`.
   - **`validate_plan` (pure):** drops empty sub-questions and those already asked (this round or
     earlier, case-insensitive), keeps at most 4, numbers them `s1, s2, ...` across rounds. One
     exception (amended 2026-12-15, instructor's decision): a sub-question asked once that ended
     `insufficient_evidence` (`retryable`) may be asked once more; the planner's message says so.
     The joiner's prompt keeps data outside the dataset's years from being asked again (q6). An
     empty round-1 plan becomes the whole question; an empty later plan ends the run `partial`
     with the knowledge.
   - **No `depends_on`, no waves:** the planner asks only what can be asked now; a dependent part
     (q7's 10-K of the year found) is the next round's sub-question.
   - **`sub_agent`:** Module 3's agent, unchanged (with its own `analyse`, whose decline is passed
     up as the sub-answer's `out_of_scope` status), invoked once per `Send`. It never raises: a
     failed agent is an `insufficient_evidence` sub-answer.
   - **`join`:** one call, `JoinDecision(knowledge, missing, answer, coverage, decision: answer |
     replan)`; it writes the final answer in the same call. It sees this round's sub-answers and
     the knowledge of earlier rounds. On the last round the message says it must answer.
     `next_after_join` (pure) enforces 2 rounds; `final_status` (pure) decides the status from the
     coverage and the sub-agents' statuses (all declined: `out_of_scope`; nothing found or no
     coverage: `insufficient_evidence`; a declined sub-question caps it at `partial`).
   - **Not prevented in code:** the joiner sending a declined part back to the planner. The
     prompt says not to, the duplicate filter drops a repeated sub-question, and the round budget
     caps any repeat at one round.
4. **`build_reflecting` and `PARSE_RETRY` move** from the Module 3 notebook to
   `m3_reflection/graph.py`; the Module 3 and Module 4 notebooks import them.
5. **No final checker in code.** The joiner can compute a figure no sub-agent checked (a ratio, a
   comparison). The notebook recommends Module 3's numeric guard over every sub-agent's evidence
   as the final checker, without implementing it.
6. **Out of the code, into the notebook's prose (§4.5):** MIR's verified fact extraction, the
   shared call budget with its reserve, dependency waves, Python-resolved plans and template
   refinement ([S4.4], [S4.5]).

## Alternatives considered

- **Keep v1 as the tutorial** — it is what learners find online, but its replanner merges two
  jobs, and the plan advances by the model's compliance. One sentence keeps the reference.
- **Keep v3's own loop, extraction and reserve** — the most hardened version, but 970 lines and
  four notebook sections of machinery the course has already taught in Modules 2 and 3.
- **A free `decline_reason` from the planner** — simpler, but the model decides scope alone
  (q6 above).
- **A separate answer call after the joiner** — one job per call, but one more call; the joiner
  already has the knowledge.
- **Keep `depends_on` with waves** — no extra round for q7, but planning a dependency is what the
  old planner got wrong (a guessed year; one conditional sub-question per candidate year).

## Consequences

- Module 4's code drops from about 1,340 lines to about 810, docstrings and prompts included
  (v1 150, v2 270, v3 380 instead of 970), and the notebook from nine sections to seven.
- v3 costs more calls per question than the old v3: each sub-question runs a whole agent (its own
  analysis, a few rounds, answer, review). It buys reuse and a status per part, not fewer calls.
- The reserve lesson ("a budget shared by parallel work needs a reserve") is told, not run.
- v3's sub-agents run as nested graph invocations inside a `Send` node: their calls reach the
  run's callbacks (`CallMeter`), and LangGraph's `max_concurrency` caps the parallelism.
- Module 5's open item (trace plan-and-execute v3) becomes simpler: each sub-agent is the Module 2
  agent Module 5 already traces, plus Module 3's nodes.
