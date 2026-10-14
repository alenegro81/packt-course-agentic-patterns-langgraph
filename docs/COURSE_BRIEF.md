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

## Format

Live workshop, 3 hours (two blocks of about 85 minutes, with a 10-minute break). Hands-on: every
pattern is a runnable LangGraph graph in a companion repository, and each segment starts from the
code of the one before.

## One-paragraph description

Most agent tutorials stop at the demo: a ReAct loop that answers one question once. This workshop
starts where that ends. You will build five agentic patterns in LangGraph: a fixed workflow, a ReAct
agent, a reflection loop, a plan-and-execute agent and agentic memory. Each one is shown in its
textbook form and then in the version that survived real use on financial research questions over
SEC filings. You will see why the language model should propose and Python should decide: who owns
the plan, who enforces the budget, who routes after a review, and what the agent is allowed to
claim. You will leave with working graphs, a set of design rules you can apply to your own agents,
and an honest view of when each pattern pays for itself and when it does not.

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
- Implement plan-and-execute in two styles: the classic plan → step → replan loop, and a
  split-call variant where the plan is validated in code and sub-questions run as parallel ReAct
  loops.
- Give an agent memory at four levels: working memory in the graph state, thread memory with
  checkpoints and human-in-the-loop interrupts, an episodic trace of every decision, and procedural
  memory: playbooks the agent learns from its own runs.
- Measure whether a pattern helped: budgets, call counts and A/B comparisons rather than
  impressions.

## Who this is for

Python developers and ML/AI engineers who have called an LLM API and built a basic RAG or chatbot,
and now need agents that behave predictably: bounded cost, traceable decisions, honest "I don't
know" answers. Useful for tech leads who must decide which pattern a use case actually needs.

## Prerequisites

- Comfortable with Python 3.11+, type hints and Pydantic models
- Basic familiarity with LLM APIs (chat messages, tool calling, structured output)
- Helpful but not required: LangChain basics, a graph database such as Neo4j
- Laptop with Python and Docker; an API key for one supported LLM provider (Azure OpenAI, OpenAI,
  Anthropic, or a local Ollama model)

## Key takeaways

1. **Workflow or agent is a design decision, not a fashion.** Start fixed; add autonomy only where
   the path genuinely cannot be known in advance.
2. **The model proposes, Python decides.** Plans are validated, budgets are counted, routing is a
   pure function of a typed verdict.
3. **Reflection is a second opinion, not a second chance at the same prompt.** A reviewer with its
   own instructions, and the retries it may request, is what makes it work.
4. **Memory is four things, not one.** Each has its own storage, lifetime and failure mode.
5. **Every pattern costs calls.** Know what it buys you; sometimes the answer is "nothing".

## Outline at a glance

| # | Segment | Duration |
|---|---|---|
| 0 | Workflows vs agents; the LangGraph mental model | 10 min |
| 1 | The fixed workflow: identifying the key elements | 25 min |
| 2 | ReAct: the classic loop, then decide / execute / evaluate as separate nodes | 40 min |
| — | Break | 10 min |
| 3 | Reflection: generator and reviewer as two calls, routing in code | 25 min |
| 4 | Plan-and-execute: replanning loop vs split-call execution | 35 min |
| 5 | Agentic memory: working, thread, episodic, procedural | 30 min |
| 6 | Wrap-up: choosing a pattern; Q&A | 5 min |

## About the author

*(placeholder: author bio, link to "Knowledge Graphs and LLMs in Action" and the "Beyond GraphRAG"
Packt course)*
