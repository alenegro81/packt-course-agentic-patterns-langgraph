# Agentic Pattern Implementation with LangGraph

Companion repository for a Packt live workshop (3 hours). It builds five agentic patterns in
LangGraph, each in textbook form and then in the version that held up in production, on one
running example: answering financial research questions from SEC filings.

| Segment | Pattern |
|---|---|
| 1 | Fixed workflow: the key elements of a LangGraph application |
| 2 | ReAct: the classic tool loop, then decide / execute / evaluate as separate nodes |
| 3 | Reflection: a generator and a reviewer as two calls, routing in Python |
| 4 | Plan-and-execute: the replanning loop vs split-call execution |
| 5 | Agentic memory: working, thread, episodic and procedural |

**Status:** repository skeleton (Module 0). See `docs/`:

- [docs/STATUS.md](docs/STATUS.md): where the work stands
- [docs/COURSE_BRIEF.md](docs/COURSE_BRIEF.md): course description for Packt
- [docs/COURSE_OUTLINE.md](docs/COURSE_OUTLINE.md): the 3-hour agenda
- [docs/SOURCE_MAP.md](docs/SOURCE_MAP.md): where each example comes from
- [docs/PLAN.md](docs/PLAN.md): build plan and decisions

## Quick setup (provisional)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install poetry && poetry install
cp .env.example .env    # choose LLM_PROVIDER, set its key, Neo4j credentials and EDGAR_USER_AGENT
pytest                  # unit tests
```

The full learner setup guide (Neo4j, dataset build) will follow once the dataset is in place.
