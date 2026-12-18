# Course outline — Agentic Pattern Implementation with LangGraph (3 hours)

Working outline for the instructor. Each segment lists its goal, the story it tells, the demos and
what learners build. Example IDs such as `[S2.3]` point to entries in
[SOURCE_MAP.md](SOURCE_MAP.md), which records where each example came from and how to cut it down
for teaching.

**Domain thread.** One domain runs through every segment: answering financial research questions
about US companies from SEC filings, with the same tools and the same handful of questions. The
patterns change; the questions stay the same, so the effect of each pattern is visible. The data
is SEC EDGAR: XBRL company facts for figures and 10-K text chunked by Item
([ADR-0001](adr/0001-sec-edgar-dataset.md)).

**Recurring questions.** Each segment returns to the same five:

1. **Who decides?** What the model decides, what Python decides, and why the boundary is there.
2. **What is in the state?** What the graph carries between nodes, and what it deliberately drops.
3. **How does it stop?** Budgets, retry caps and recursion limits, enforced in code.
4. **What does it cost?** LLM calls per question, measured.
5. **How does it fail, and does it fail honestly?** "Insufficient evidence" and "partial" are
   valid answers.

---

## 0 · Opening: workflows vs agents (10 min)

**Goal:** a shared vocabulary and a reason to care about the difference.

- *Workflow* = LLM calls along code paths you defined. *Agent* = the LLM chooses the path at run
  time. (Same distinction as Anthropic's "Building effective agents", Dec 2024.)
- The autonomy spectrum we will climb: fixed chain → router → tool loop → reviewed loop →
  planner → learner.
- The LangGraph mental model in one slide: a typed **state**, **nodes** that return partial state
  updates, **edges** (static or conditional), compile, run.
- The one rule for the whole course, which comes out of all the source projects: **the model
  proposes, Python decides.**

## 1 · The fixed workflow: identifying the key elements (25 min)

**Goal:** learners can name, and find in any LangGraph codebase, the elements every graph shares.

**Story:** start from a one-shot RAG baseline written as four plain functions (embed → retrieve →
build context → generate) `[S1.1]`. It works on single-fact questions and fails on anything
multi-hop. Rewrite it as a `StateGraph` and name each element as it appears.

**Key elements, introduced one at a time:**

| Element | What to show |
|---|---|
| State (`TypedDict`) | Declared keys only. LangGraph drops undeclared keys, and changes made inside routing functions are lost `[S1.4]` |
| Node | A plain function `state → partial update`, callable on its own in a notebook `[S1.2]` |
| Dependency injection | `functools.partial` or closures, so models and tools are not stored in the state `[S1.2]`, `[S1.3]` |
| Edges | `START → a → b → END`; then a conditional edge |
| Routing | The node decides and writes `next`; the edge only reads it: `lambda s: s["next"]` `[S1.3]` |
| Compile and run | `compile()`, `invoke`, `stream` for step-by-step output, `recursion_limit` |
| A deterministic router | Python, not an LLM, decides which branches run when the decision is a data check `[S1.5]` |

**Discussion: when a graph is overkill.** A bounded `for` loop with no branching does not need a
compiled graph `[S1.6]`.

**Hands-on:** convert the baseline into a 3-node graph; add a conditional edge that skips
generation when retrieval returns nothing.

## 2 · ReAct: the classic loop, then the extended version (40 min)

**Goal:** build the canonical tool loop, see where it breaks, and rebuild it as separate nodes.

### 2a — Classic ReAct (15 min)

- **Prebuilt:** `create_agent(model, tools, system_prompt=...)` (LangChain 1.x); note that the
  older `langgraph.prebuilt.create_react_agent` still appears in notebooks `[S2.1]`.
- **Hand-written:** `bind_tools` → model call → run each `tool_call` → append a `ToolMessage` →
  loop until the model makes no tool call. Add the guards that real use needed: duplicate-call
  detection, a cap on calls per round, a cap on rounds, unknown-tool handling `[S2.2]`.
- **Tools are prompts.** The tool docstring is the only place tool behaviour is described, so it
  cannot drift from the code `[S2.3]`. Tools generated at run time from a JSON catalogue of
  parameterised Cypher queries `[S2.4]`.

### 2b — Extended ReAct: decide / execute / evaluate as separate nodes (25 min)

**Story:** the classic loop keeps every raw tool result in the message history; by round four the
context is full of chunks, and the model loops on the same query. Split one ReAct turn into
separate nodes `[S2.5]`:

```
strategy (thought + tool calls) → execute tools → evaluate (grow knowledge, feedback) ⇄ retry
                                                 → answer → (segment 3: reflect)
```

- **Strategy node:** the model plans tool calls but does not run them. It sees the question, the
  *knowledge so far*, a compact log of past calls, and the evaluator's feedback. Its `<thinking>` is
  kept and shown to the next round `[S2.6]`.
- **Execute node:** plain Python runs the tools, deduplicates results and logs every call.
- **Evaluate node:** a structured verdict `{sufficient, growing_knowledge, feedback}`. The
  *growing knowledge* replaces the raw chunks: the answer step never sees them. This is context
  compression designed into the graph.
- **The grader must know the tools.** Without the tool catalogue, the grader asks for sources the
  agent cannot reach ("check Bloomberg") and burns every retry `[S2.7]`.
- **Optional variant, if time allows: tool steps as structured output.** Instead of native tool calling, each step is a
  typed object with flat optional argument fields; Python builds the call, drops arguments the tool
  does not take, and rejects disallowed or duplicate calls `[S2.8]`.
- **Fallbacks:** when the model returns no tool call, run a default search rather than stopping.

**Hands-on:** run the same three questions through 2a and 2b; compare the number of rounds, the
context size and the answers.

## — Break (10 min)

## 3 · Reflection: two calls, Python routing (25 min)

**Goal:** implement reflection as an independent review, not as the generator criticising itself
in the same conversation.

**Textbook first (3 min):** the generate ↔ critique message loop (LangGraph's reflection and
Reflexion tutorials). The weakness: the critic shares the generator's context and blind spots, the
loop has no natural stop, and "please improve" rarely says what to fix.

**The variant taught here:**

1. **Generator call:** produces a draft.
2. **Reviewer call:** a *different* prompt and role, sees the draft and the evidence, returns a
   typed verdict whose decision field comes last (the model reasons before it decides):
   `accept | accept_partial | retry_retrieval | retry_answer | give_up`, plus `feedback`
   `[S3.3]`, `[S3.4]`.
3. **Python routes.** A pure function maps the verdict and the remaining budget to the next edge.
   When a retry is refused for budget, it finalises honestly: a draft with a stated gap becomes
   PARTIAL, and an insufficient draft stays insufficient `[S3.4]`.

**Progression of examples:**

- *One bounded reflection pass, no loop:* entity extraction, a "what did you miss?" pass, merged
  in Python, with a code backstop for what the prompt could not enforce `[S3.1]`.
- *Three-way answer grading:* `retry_answer` (the knowledge was there, the answer misused it) vs
  `retry_retrieval` (the knowledge is missing) vs `end` `[S3.2]`.
- *A deterministic check as a reviewer:* a numeric guard turns "this figure is not in the cited
  evidence" into a `problem` that triggers one bounded retry with that exact feedback `[S3.5]`.

**Design rules:** tell the reviewer how many retries are left; tell it what retrieval can and
cannot reach; never let the reviewer's verdict be the stopping rule.

**Hands-on:** add the reviewer and the router to the segment 2b agent; make it give up gracefully.

## 4 · Plan-and-execute (35 min)

**Goal:** see three plan-and-execute designs, each fixing what the one before could not do, and
know when each is worth its cost. (Design: ADR-0010.)

**v1 — plan once, check progress (7 min)** `[S4.1]`: planner → execute the step at a cursor with a
ReAct sub-agent → a **checker** (its own prompt; flat `Check`, decision last: *answer* or
*continue*) → loop. The checker never changes the plan; Python advances the cursor, so the plan's
length bounds the run. One sentence on the LangGraph tutorial, whose replanner rewrites the
remaining plan after every step (`Union[Response, Plan]`).

**v2 — the replanner as knowledge curator (8 min)** `[S4.2]`: structured steps
(`action`, `description`, `reason`); the replanner always rewrites a curated `knowledge` field and
chooses *answer*, *continue* (Python advances the cursor) or *replan* (feedback to the planner for
a new plan). A flat `Act` with the decision last, because some providers' structured output
rejects `oneOf`; `open_moves` and `next_after_replan` enforce the step and replan budgets. Prompts
written for full autonomy: no step may ask the user anything.

**v3 — sub-questions, one agent each, a joiner (15 min)** `[S4.3]`, `[S4.5]`:

```
plan ─fan_out─┬→ END                          (out of scope: one call, no retrieval)
              └→ sub_agent × N (Send) → join ─┬→ plan   (what is still missing; 2 rounds at most)
                                              └→ END    (the final answer, an honest status)
```

- **The planner decides scope first** (the analysis fields of Module 1; Python applies the same
  rule), then writes self-contained sub-questions that can be asked **now**: a part that depends
  on another's answer waits for the next round.
- **Python owns plan validity:** empty and repeated sub-questions dropped, at most four, ids
  numbered across rounds.
- **Each sub-question is answered by Module 3's agent**, unchanged, in parallel with `Send`; each
  ends with its own status (a decline included).
- **The joiner** (LLMCompiler's term) collects the round's answers, curates the knowledge, lists
  what is missing, and either answers in the same call or sends the planner back. Python enforces
  the round budget and computes the status from the parts.

**What v3 leaves out (5 min, prose only)** `[S4.4]`, `[S4.5]`: a final checker for figures the
joiner computes (Module 3's guard over every sub-agent's evidence); verified fact extraction; one
call budget for the whole run, with a reserve for the work after the fan-out; plans resolved in
Python and template refinement.

**Comparison slide:**

| | v1 fixed plan | v2 curated | v3 sub-questions |
|---|---|---|---|
| Plan | free-text steps, fixed | structured steps; a new plan on replan | sub-questions, per round |
| Judged by | a checker after each step | a replanner after each step | a joiner after each round |
| Execution | sequential ReAct steps | sequential ReAct steps | Module 3's agent per sub-question, in parallel |
| Knowledge | raw step results | curated by the replanner | checked sub-answers, curated by the joiner |
| Ending | free text | free text | an honest status |
| LLM calls (q7, our runs) | 9 | 11-12 | 13-27, depending on the plan |

**Hands-on:** run q7 through Module 3's agent and v1, v2, v3; compare calls, coverage, and which
ones can say in a field that the answer is incomplete.

## 5 · Agentic memory (30 min)

**Goal:** separate the kinds of memory people lump together (three ideas: the state, the thread,
agentic memory), and show how a system traces an agent's decisions and extracts knowledge with
Neo4j Agent Memory (`neo4j-agent-memory`, Neo4j Labs), in the graph (ADR-0009, amended
2026-12-18).

| Memory | Lifetime | Implementation shown |
|---|---|---|
| **State** | one run | Module 2's extended agent streamed on q4: what each node wrote, how the attempt log and evidence grow (reducers) and the knowledge is rewritten; a node called by hand `[S5.1]` |
| **Thread / short-term** | one conversation | a checkpointer around the agent: `rewrite` (a follow-up made to stand alone) → `research` (the agent, fresh state each turn); the thread keeps the messages; a question with no company resolved by the next turn `[S5.2]` |
| **Episodic / trace** | permanent | the extended ReAct agent traced from outside the graph: one `ReasoningStep` per node update, `ToolCall`s, `TOUCHED` companies, `RETRIEVED` and `CITED` evidence, a `TraceOutcome` with the honest status `[S5.3]`, `[S5.4]` |
| **Entities / long-term** | permanent | question and answer stored as messages; the library extracts entities and relations (LLM extractor, `poleo` schema) onto the course's own `:Company` nodes |
| **Reuse** | next runs | described, not built: traces distilled into playbooks, entities as context, audit queries for tuning `[S5.5]` |

- **Build vs adopt:** a thin port is the only module that imports the library; our LLM and
  embedding providers, so the provider stays a setting and every call the library makes is
  counted. One slide on the hand-built ContextGraph it replaces.
- **In the graph:** trace → step → tool call → chunk → filing → company, and message → entity;
  audit queries: why a run stopped, chunks retrieved but never cited, an answer back to its
  sources, which entities a conversation touched.
- **Memory hygiene rules that came from real failures:** a memory library must not make LLM calls
  you do not log; refuse a configuration that silently reroutes memory to a hosted service.
- **The honest result (closing point):** learned memory (playbooks) on held-out companies cut
  retrieval iterations, but the blind-rated score was 3.83 with guidance vs 4.10 without, at 24%
  more LLM calls `[S5.6]`. Learned memory is a hypothesis to test, not a feature to switch on.

**Hands-on:** hold a conversation on one thread; trace a run and explore it in Neo4j; trace a
two-turn conversation (the agent traced inside the conversation's `research` node).

## 6 · Wrap-up (5 min)

- A decision tree: fixed path known? → workflow. Tools but short horizon? → ReAct. Correctness
  matters more than latency? → add a reviewer. Many independent parts? → plan-and-execute with
  sub-question agents. Repeated tasks with feedback? → consider learned memory, and measure it.
- The checklist each pattern must pass: typed state, decisions in nodes, budgets in Python, honest
  statuses, a trace of every decision.

---

## Optional extensions (if a segment runs short, or for a longer version)

- **Multi-agent debate:** Bull and Bear argue from the same evidence for a capped number of rounds,
  then an Arbiter decides; the Arbiter names a metric and an anchor and Python computes the
  threshold `[X.1]`.
- **Guardrails as a pattern:** a numeric guard and citation checking between the LLM and the user
  `[X.2]`.
- **Versioned prompts:** prompts as files loaded by hash; every call stamped with provider, model
  and prompt version, so evaluations stay interpretable `[X.3]`.
- **Evaluating patterns:** A/B on the same questions, blind rating, calls per question; e.g. the
  plan-and-execute redesign moved answered-or-partial from 2/12 to 8/12 `[X.4]`.
