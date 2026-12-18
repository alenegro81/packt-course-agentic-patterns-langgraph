# Slide brief: Agentic Pattern Implementation with LangGraph (3-hour live workshop)

Instructions for generating the slide deck. Paste this whole file as the prompt.

---

## 1. What the deck is for

This is a live 3-hour workshop. **Most of the time is spent in Jupyter notebooks, on the code.**
The slides do two jobs only:

1. **At the start (about 10 minutes):** give the big picture: why this workshop exists, what we
   will build, in what order, and the rules that run through every module.
2. **During the session:** short "you are here" slides between notebooks, so people always know
   which pattern we are on, what problem it solves, and what comes next.

Keep it small: **about 20 slides in all.** No slides that explain code line by line; the code is
on screen in the notebooks and is shared in full afterwards.

## 2. Style rules

- Few words per slide. Headlines that make a claim ("Reflection is a second opinion, not a second
  attempt"), not topic labels ("Reflection").
- No code on slides, except at most a tiny graph sketch (boxes and arrows) per pattern.
- One recurring visual: a **roadmap** of the five modules. It opens the talk, then comes back at
  each module change with the current module highlighted and the finished ones shown as done.
- Diagrams as simple box-and-arrow graphs (nodes and edges): it is a LangGraph course and the
  speaker loves graphs, so graphs are the visual language of the deck.
- Footer on every slide: `Agentic Patterns with LangGraph · Packt · Alessandro Negro`.
- No internal project names or file paths other than the notebook names listed below.
- If the output is Marp, use this front matter:

  ```yaml
  ---
  marp: true
  theme: course-negro
  size: 16:9
  paginate: true
  footer: "Agentic Patterns with LangGraph · Packt · Alessandro Negro"
  ---
  ```

  The theme has these per-slide layouts (`<!-- _class: name -->`): `title` for the first slide,
  `divider` for the module transition slides, `demo` for "now to the notebook" moments, `cols-2`
  for the textbook-vs-production slide, `quote` for "the model proposes, Python decides", and
  `image-full` for diagrams.

## 3. The messages the deck must carry

These are the points the speaker wants the audience to leave with. Each one should be on a slide
of its own in the opening section.

### 3.1 Beyond the textbook (the main message)

Books and provider tutorials present each pattern in its basic form, and that is the right way to
**teach the idea**. But they stop where the real problems start. Aspects that only show up during
development are left out: what happens when the context fills up with tool output, when the model
loops on the same search, when a critic shares the generator's blind spots, when a replanner
rewrites the plan forever, when the evidence simply is not there.

This workshop shows **each pattern twice**: first the textbook version, then the version that held
up in production, and **every change is motivated by a failure we watch the previous version
hit**, live, on the same questions.

Suggested slide: two columns, "What the books and tutorials show" vs "What you find out when you
build it", one row per pattern (use the table in section 5).

### 3.2 Why LangGraph

- Any pattern translates into a clear graph: a typed **state**, **nodes** that are plain
  functions, **edges** (fixed or conditional). What you draw on the whiteboard is what you run.
- Extending a pattern means adding a node or an edge, not rewriting a framework's internals. Every
  "production" version in this workshop is the textbook graph plus a few nodes.
- The graph can be drawn from the code, so the picture never drifts from what runs.
- And, honestly: the speaker's passion for graphs. The same idea runs through the data layer
  (filings, facts and the agent's own decision traces live in a Neo4j graph).

### 3.3 The one rule: the model proposes, Python decides

Plans are validated in code, budgets (rounds, retries, LLM calls) are counted in code, and a
reviewer returns a typed verdict that a plain Python function routes. This rule comes back in
every module.

### 3.4 Five questions we ask of every pattern

1. **Who decides?** What the model decides, what Python decides, and why the line is there.
2. **What is in the state?** What the graph carries between nodes, and what it deliberately drops.
3. **How does it stop?** Budgets, retry caps and recursion limits, enforced in code.
4. **What does it cost?** LLM calls per question, measured.
5. **Does it fail honestly?** `answered`, `partial`, `insufficient_evidence` and `out_of_scope`
   are all valid answers.

### 3.5 Practical notes for the audience

- **No need to take notes on the code.** The full repository (code, notebooks, dataset) is shared
  with everyone at the end. Focus on the design decisions.
- **The modules grow in complexity**, and each one reuses the previous: Module 3's agent becomes
  the worker inside Module 4, Module 2's agent is the one Module 5 traces.
- **We focus on retrieval and reasoning only.** How the dataset was built (EDGAR ingestion,
  chunking, the graph schema, embeddings) was covered in the previous Packt course,
  *Beyond GraphRAG*: [LINK TO PREVIOUS COURSE]. Here the dataset is ready and loads with one
  command.

## 4. The domain (one slide)

One domain for the whole workshop: **a research agent that answers financial questions from SEC
EDGAR filings.**

- 5 US companies: Walmart, Home Depot, Tesla, Microsoft, NVIDIA.
- Financial figures (XBRL company facts) for fiscal 2016 to 2025; the text of the annual reports
  (10-Ks) for fiscal 2023 to 2025, chunked by section, with vector and full-text search, in Neo4j.
- **The same seven questions run through every pattern**, so the effect of each pattern is
  visible, in the answers and in the number of LLM calls:

| # | Kind | Question |
|---|---|---|
| q1 | a figure | What was Walmart's net income in fiscal 2025? |
| q2 | text | What risks does Tesla see in its supply of battery cells? |
| q3 | multi-year | How did NVIDIA's revenue change from fiscal 2023 to fiscal 2025? |
| q4 | comparison | Compare Walmart's and Home Depot's capital expenditures in fiscal 2024. |
| q5 | out of scope | How did Apple's revenue change in fiscal 2024? (Apple is not in the data) |
| q6 | unanswerable | What was Microsoft's net income in fiscal 2015? (outside the data's years) |
| q7 | dependent | In which of fiscal 2023 to 2025 was Walmart's net income lowest, and what does its 10-K for that year say drove the decrease? |

q5 and q6 are there on purpose: the right answer is to say so.

## 5. The roadmap: five patterns, textbook vs what we build

This is the content of the roadmap slide and of the "beyond the textbook" slide. Each module
climbs one step up the autonomy ladder: fixed path → tool loop → reviewed loop → planner →
memory.

| Module | Pattern | Textbook / tutorial version | What development taught us | What we build |
|---|---|---|---|---|
| 1 | Fixed workflow | One-shot RAG: embed, retrieve, generate | State pitfalls that fail silently (undeclared keys dropped, routers cannot write state, parallel writes need a reducer). A fixed pipeline checks that evidence *exists*, not that it is the *right* evidence | The same pipeline as a graph: scope decided before retrieval, one search per company in parallel, honest endings |
| 2 | ReAct | One loop: model, tools, repeat until no tool call | Raw tool output piles up in the context; the model repeats the same search; a grader that does not know the tools asks for sources the agent cannot reach | Guards on the loop (rounds, duplicates, calls per round), then one turn split into **strategy → execute → evaluate**, keeping a compact *growing knowledge* instead of the message history. It buys control, not tokens |
| 3 | Reflection | Generator and critic talk in one conversation ("please improve") | The critic shares the generator's blind spots, the loop has no natural stop, and vague feedback fixes nothing: feedback must say what would be right | Two independent calls: a reviewer with its own prompt returns a **typed verdict** (accept, accept partial, retry retrieval, retry answer, give up); a pure Python function routes it and enforces the retry budget; a numeric guard checks every figure against the evidence |
| 4 | Plan-and-execute | Plan, execute a step, a replanner rewrites the rest of the plan after every step | The replanner never has to stop; a "plan or answer" union schema confuses models and some providers reject it; a part that depends on another's answer cannot be planned upfront | Three versions, each fixing the previous: **v1** fixed plan + a checker; **v2** a replanner that curates knowledge and can ask for a new plan; **v3** sub-questions answered in parallel by Module 3's agent, a **joiner** that answers or asks for what is missing, at most two rounds |
| 5 | Agentic memory | "Add a vector store of past conversations" | Memory is several things with different lifetimes; a thread keeps only what you put in the state; a memory library must not make LLM calls you cannot see; extracted knowledge is a model's reading, not facts; learned memory does not automatically help | Three ideas: the **state** (what the agent has done so far in one run), a **checkpointer** that keeps a conversation across turns, and **agentic memory**: a trace of every decision in Neo4j with Neo4j Agent Memory, knowledge extracted from the conversation, the queries that audit them, and a preview of how it could improve the next run |

## 6. Agenda and timing (3 hours)

| Time | Segment | Notebook | Slides |
|---|---|---|---|
| 0:00 – 0:10 | Opening | none | Opening section (section 7, slides 1–10) |
| 0:10 – 0:35 | Module 1: the fixed workflow, and the anatomy of a LangGraph graph | `module_01_workflow.ipynb` | 1 roadmap slide |
| 0:35 – 1:15 | Module 2: ReAct, classic then extended | `module_02_react.ipynb` | 1 roadmap slide |
| 1:15 – 1:25 | Break | | 1 slide |
| 1:25 – 1:50 | Module 3: reflection, two calls and Python routing | `module_03_reflection.ipynb` | 1 roadmap slide |
| 1:50 – 2:25 | Module 4: plan-and-execute, three ways | `module_04_plan_execute.ipynb` | 1 roadmap slide + 1 comparison slide |
| 2:25 – 2:55 | Module 5: agentic memory | `module_05_memory.ipynb` | 1 roadmap slide |
| 2:55 – 3:00 | Wrap-up | none | 3 slides |

## 7. Slide-by-slide plan

### Opening (10 minutes, about 10 slides)

1. **Title.** "Agentic Pattern Implementation with LangGraph". Subtitle: *Five patterns, from the
   textbook to the version that holds up in production.* Speaker name, Packt.
2. **The problem.** A ReAct demo that calls two tools and answers is easy. Keeping an agent
   reliable is not: it loops on the same search, loses track of what it found, spends its whole
   budget on step one, answers confidently without evidence.
3. **Beyond the textbook** (message 3.1). Two columns: what books and tutorials show / what you
   find out when you build it. Close with: "Each pattern twice: the textbook version, then the
   one that held up."
4. **Workflows vs agents.** Workflow: LLM calls along paths you wrote. Agent: the model chooses
   the path at run time. Which one is a design decision, not a fashion: start fixed, add autonomy
   only where the path cannot be known in advance.
5. **Why LangGraph** (message 3.2). Show the anatomy as a tiny graph: state → node → edge →
   conditional edge → END. One line: "what you draw is what you run".
6. **The rule: the model proposes, Python decides** (message 3.3).
7. **Five questions for every pattern** (message 3.4).
8. **The domain and the seven questions** (section 4). Mention that the dataset is ready, and that
   how it was built is in the previous course (link).
8b. **The architecture**: one slide, described in `ARCHITECTURE_SLIDE_BRIEF.md`.
9. **The roadmap** (section 5, short form): five steps up the autonomy ladder, each with one line.
   This is the image that comes back at every module change.
10. **How to follow today** (message 3.5): no notes on the code, everything is shared at the end;
    modules grow in complexity and build on each other; we focus on retrieval and reasoning.
    Agenda with times (section 6).

### Module transitions ("you are here", one slide each)

Each transition slide shows the roadmap with the current module highlighted, plus three lines:
**the problem** this pattern solves, **the textbook version**, **what we add**. Add the small
graph sketch given below.

- **Module 1: Fixed workflow.** Problem: a one-shot RAG pipeline works on single facts and fails
  on anything with more than one step. We learn the building blocks every LangGraph app shares
  (state, nodes, edges, conditional routing, `Send`, compile and stream) and three state pitfalls
  that fail silently.
  Sketch: `analyse → (out of scope? END) → search per company (parallel) → answer → END`.

- **Module 2: ReAct.** Problem: the classic loop keeps every raw tool result; by round four the
  context is full and the model repeats itself. We build the loop twice (prebuilt, then by hand
  with guards), then split one turn into separate nodes.
  Sketch: `strategy → execute tools → evaluate ⇄ (retry) → answer`. Note: "the tool docstring is
  the only tool prompt".

- **Break.** "Up next: agents that review their own work, and agents that plan."

- **Module 3: Reflection.** Problem: a critic in the same conversation shares the generator's
  blind spots and never knows when to stop. We add a deterministic check and an independent
  reviewer to Module 2's agent.
  Sketch: `… → answer → check → review → (accept | retry answer | retry retrieval | give up)`,
  with "routed by Python, within a budget".

- **Module 4: Plan-and-execute.** Problem: questions with several parts, or a part that depends
  on another's answer (q7). Three designs, each fixing what the previous could not do.
  Sketch of v3:
  `plan → sub-agent × N (parallel) → join → (plan again, at most 2 rounds | END)`.
  **Comparison slide** right after the notebook, before Module 5:

  | | v1 fixed plan | v2 curated | v3 sub-questions |
  |---|---|---|---|
  | Plan | free-text steps, fixed | structured steps; a new plan on replan | sub-questions, per round |
  | Judged by | a checker after each step | a replanner after each step | a joiner after each round |
  | Execution | sequential ReAct steps | sequential ReAct steps | Module 3's agent per sub-question, in parallel |
  | Knowledge | raw step results | curated by the replanner | checked sub-answers, curated by the joiner |
  | Ending | free text | free text | an honest status |
  | LLM calls on q7 (our runs) | 9 | 11–12 | 13–27, depending on the plan |

  Takeaway line: "More structure costs calls. What it buys is control and an honest status."

- **Module 5: Agentic memory.** Problem: "memory" is used for several different things. We
  separate them into three ideas, by lifetime:

  | Memory | Lifetime | How |
  |---|---|---|
  | State | one run | the graph state, passed from node to node: what the agent has done so far (we have used it since Module 1) |
  | Thread | one conversation | a checkpointer saves the state under a `thread_id`; the next turn starts from it, so "And Home Depot's?" makes sense |
  | Agentic memory | permanent | a trace of every decision (steps, tool calls, retrieved and cited evidence) and the knowledge extracted from the conversation, in Neo4j with Neo4j Agent Memory |

  One line under the table: "Next step, not built today: reuse it. Past traces become playbooks,
  remembered entities become context. Measure it first."

  Sketch: `state (one run) → thread (one conversation) → trace + knowledge in Neo4j (permanent)
  → reuse (next run)`, the last box dashed. A second, smaller sketch:
  `trace → step → tool call → chunk → filing → company`, all in one graph.

### Wrap-up (5 minutes, 3 slides)

1. **Choosing a pattern** (decision tree): fixed path known? → workflow. Tools and a short
   horizon? → ReAct. Correctness matters more than latency? → add a reviewer. Many independent
   parts? → plan-and-execute with sub-question agents. Repeated tasks with feedback? → consider
   learned memory, and measure it.
2. **The honest result.** In a production project, learned memory (playbooks distilled from past
   runs) cut retrieval iterations on unseen companies, but blind-rated answers scored **3.83 with
   guidance vs 4.10 without, at 24% more LLM calls**. Learned memory is a hypothesis to test, not
   a feature to switch on. Every pattern costs calls: know what it buys you.
3. **Takeaways and resources.**
   - Workflow or agent is a design decision. Start fixed.
   - The model proposes, Python decides.
   - Reflection is a second opinion, not a second attempt at the same prompt.
   - Memory is several things, not one.
   - Every pattern costs calls; measure it.
   - The full code, notebooks and dataset: [LINK TO REPOSITORY]. Previous course on building the
     dataset and graph retrieval: [LINK TO PREVIOUS COURSE]. Thank you / Q&A.

## 8. Placeholders to fill before generating

- `[LINK TO PREVIOUS COURSE]`: the Packt page of *Beyond GraphRAG*.
- `[LINK TO REPOSITORY]`: where attendees get the code at the end.
