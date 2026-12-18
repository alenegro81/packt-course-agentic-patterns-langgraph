# Course brief — for Packt

> Draft for the Packt listing and promotion. Everything here is learner-facing: no internal
> project names, no repository paths. The internal working material is in
> [COURSE_OUTLINE.md](COURSE_OUTLINE.md) and [SOURCE_MAP.md](SOURCE_MAP.md).

---

## Title

**Agentic Pattern Implementation with LangGraph**

Subtitle options (pick one):

1. *From fixed workflows to agents that plan, reflect and remember: production patterns in LangGraph*
2. *Building reliable LLM agents: ReAct, reflection, plan-and-execute and memory, the way they run in production*
3. *Five agentic patterns, built step by step, with the failures that shaped them*

## Proposal

**Agentic Pattern Implementation with LangGraph**

A ReAct loop that calls a couple of tools and answers a question is easy to demo. Keeping it
reliable is not: on real questions an agent loops on the same search, loses track of what it has
already found, spends its whole budget on the first step, or answers confidently when the evidence
isn't there. This course is about the patterns that fix those failures, and about the design
decisions behind them.

Across three hours, we'll build five agentic patterns in LangGraph — a fixed workflow, ReAct,
reflection, plan-and-execute and agentic memory — on a single project: a research agent that
answers financial questions from real SEC filings. Each pattern is shown twice: first in its
textbook form, then in the version that held up in production, and every change is motivated by a
failure we just watched the previous version hit. The same questions run through every pattern, so
you can see what each one changes, both in the answers and in the number of LLM calls it costs.
Because the full codebase is written upfront and shared with you, the sessions stay focused on
design decisions rather than live typing.

By the end, our agent can handle questions such as:

- What did a company spend on capital expenditure in its latest fiscal year, given that its fiscal
  year does not end in December?
- How did revenue and R&D spending evolve over the last five years, and how did management explain
  the changes?
- Which new risks did a company start flagging in its annual report between two years?
- How did two companies in the same sector compare on operating cash flow over the same period?
- And a question the filings cannot answer, where the right response is to say so.

These span simple lookups, multi-step and multi-year reasoning, comparison, and honest refusal.

### Who this course is for

This course is aimed at ML and AI engineers, data scientists and Python developers who have built
with LLMs — a RAG pipeline, a chatbot, a first tool-calling agent — and now need agents that behave
predictably: bounded cost, traceable decisions and honest answers. No prior LangGraph experience is
required; its concepts are introduced as the patterns need them. Working code is provided
throughout; the teaching focuses on why each design choice is made and when each pattern is worth
its cost. Tech leads deciding which pattern a use case actually needs will find it useful too.

### A note on data

The project uses SEC EDGAR, the free public database of US company filings: the narrative text of
annual reports (10-Ks) and the financial figures companies report in machine-readable form (XBRL).
A prepared dataset covering a handful of large US companies ships with the course, so there is
nothing to buy and nothing to scrape. The patterns themselves are domain-agnostic: they transfer
directly to legal, compliance, customer support or any domain where an agent has to research before
it answers.

### Technology stack

- **LangGraph** for every pattern, with LangChain for model and tool integrations.
- **LLMs from several providers** (OpenAI, Azure OpenAI, Anthropic, or a local model through
  Ollama). The provider is a configuration setting, so the same graphs run on any of them and you
  can compare models on the same questions.
- **Neo4j** as the graph that holds the filings, with vector and full-text search for retrieval,
  and as the store for the agent's traces and long-term memory.
- **Neo4j Agent Memory** (`neo4j-agent-memory`, from Neo4j Labs) for the agent's decision traces and
  the entities it extracts from conversations.
- **Python** and **Pydantic** for typed state and structured model outputs, with the data coming
  from **SEC EDGAR**.

### Course structure

**Module 1 — Workflows, agents and the anatomy of a LangGraph graph (~35 min)**
We'll start by separating workflows, where the path is fixed in code, from agents, where the model
chooses it, and see why that choice is a design decision rather than a fashion. Then we'll take a
one-shot RAG pipeline and rebuild it as a LangGraph graph, naming every building block as it
appears: typed state, nodes as plain functions, conditional edges, compilation and streaming, and
the two state pitfalls that catch almost everyone. The result works on simple lookups and visibly
fails on anything that needs more than one step, which sets up everything that follows.

**Module 2 — ReAct: from the classic tool loop to an agent that tracks its own progress (~40 min)**
We'll build the canonical ReAct agent twice, first with the prebuilt agent and then as a
hand-written loop, adding the guards real use demands: round limits, duplicate-call detection, and
tool descriptions that serve as the only tool prompt. Then we'll watch it break on longer
questions, as raw tool output piles up in the context, and rebuild it as separate strategy, execute
and evaluate steps that keep a compact working knowledge instead of an ever-growing message
history. Same tools, same questions: fewer rounds and better answers.

**Module 3 — Agents that review and plan: reflection and plan-and-execute (~55 min)**
Reflection works when it is a second opinion, not a second attempt at the same prompt. We'll
implement a generator and an independent reviewer that returns a typed verdict (accept, partial,
retry the research, retry the answer, give up), with Python routing the verdict and enforcing retry
budgets. Then we'll build plan-and-execute three ways: a fixed plan with a progress check after
each step; a replanner that curates what has been learned and can send the planner back with
feedback; and a planner that splits the question into sub-questions, each answered in parallel by
the reviewed agent we have already built, with a final step that either answers or asks the
planner for what is still missing. We'll compare them on a question whose second part depends on
the first, in coverage and in cost.

**Module 4 — Agentic memory, and choosing the right pattern (~30 min)**
Memory is several things, not one. We'll see the graph state as the agent's running memory, use
a checkpointer to hold a conversation of several turns, and then use Neo4j's agent memory
library to record every decision the agent makes as a trace in Neo4j: each step, each tool call,
the evidence it retrieved and the evidence it cited, linked to the companies and filings in the
same graph. The library also extracts entities from the conversation, and we'll see what it gets
right and what it gets wrong. We'll close with an honest evaluation, in which learned memory made
the agent faster but not better, and with a decision tree for choosing the right pattern for your
own use case.

## Short description (for cards and social posts, under 300 characters)

Build five agentic patterns in LangGraph (fixed workflow, ReAct, reflection, plan-and-execute and
memory), each first in textbook form and then in the version that held up in production.

## What you will learn

- Identify the building blocks every LangGraph application shares (state, nodes, edges,
  conditional routing, compilation) by turning a fixed RAG pipeline into a graph.
- Build a ReAct agent twice: with the prebuilt agent, and as a hand-written tool loop. Then extend
  it into separate *decide → execute → evaluate* nodes that keep a compact working knowledge
  instead of an ever-growing message history.
- Implement reflection as two independent model calls (a generator and a reviewer with its own
  prompt and a typed verdict), with Python routing the result and enforcing retry budgets.
- Implement plan-and-execute in three styles: a fixed plan with a progress check, a replanner
  that curates knowledge and can trigger a new plan, and sub-questions answered by parallel agents,
  joined by a step that answers or replans.
- Give an agent memory at several levels: working memory in the graph state, thread memory with
  a checkpointer for conversations of several turns, a trace of every decision in Neo4j, and entities
  extracted from the conversation, using Neo4j's agent memory library.
- Measure whether a pattern helped: budgets, call counts and A/B comparisons rather than
  impressions.

## Prerequisites

- Comfortable with Python 3.11+, type hints and Pydantic models
- Basic familiarity with LLM APIs (chat messages, tool calling, structured output)
- Helpful but not required: LangChain basics, a graph database such as Neo4j
- Laptop with Python 3.11+ and either Docker or a free Neo4j cloud instance
- An API key for one supported LLM provider (OpenAI, Azure OpenAI, Anthropic), or a local Ollama
  model
- No data subscription: the prepared dataset ships with the companion repository and loads with
  one command; embeddings run locally

## Key takeaways

1. **Workflow or agent is a design decision, not a fashion.** Start fixed; add autonomy only where
   the path genuinely cannot be known in advance.
2. **The model proposes, Python decides.** Plans are validated, budgets are counted, routing is a
   pure function of a typed verdict.
3. **Reflection is a second opinion, not a second chance at the same prompt.** A reviewer with its
   own instructions, and the retries it may request, is what makes it work.
4. **Memory is several things, not one.** Each has its own storage, lifetime and failure mode.
5. **Every pattern costs calls.** Know what it buys you; sometimes the answer is "nothing".

## About the author

*(placeholder: author bio, link to "Knowledge Graphs and LLMs in Action" and the "Beyond GraphRAG"
Packt course)*
