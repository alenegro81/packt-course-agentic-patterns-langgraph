# Slide brief: the architecture slide

Instructions for generating **one slide**: the architecture of the workshop's system, with its
basic elements. Paste this whole file as the prompt. It belongs to the deck described in
`WORKSHOP_SLIDES_BRIEF.md` (same style, footer and theme).

---

## 1. Purpose

One picture, shown in the opening right after the slide on the domain and the seven questions.
It answers "what are the moving parts, and which of them is this workshop about?". The audience
should see at a glance:

- **Neo4j is the single store**, for the data the agent reads *and* for the agent's memory, in one
  graph.
- **The dataset build is a separate script, out of scope today.**
- **The LangGraph engine is where the workshop happens**: the five patterns as graphs.
- The model provider is a setting, and the agent reaches the data only through a small set of
  tools.

## 2. Headline

"One graph for the data and the memory; LangGraph for the reasoning"

(Or shorter: "The architecture: one graph, five patterns".)

## 3. The boxes

Lay it out left to right in three zones. Use boxes and arrows (graphs are the visual language of
the deck). Keep labels short; the text in parentheses is for small captions under a box title.

### Zone A, left: dataset build (greyed out or dashed, with an "out of scope today" tag)

1. **SEC EDGAR** (external source): XBRL company facts (figures) and 10-K annual reports (text).
2. **`build_dataset.py`**: a box with the script name, two steps inside:
   - `fetch`: EDGAR → prepared files (shipped with the course, so nobody needs to fetch)
   - `load`: prepared files → Neo4j, with local embeddings (`bge-small-en-v1.5`, no API key)
3. Tag on the zone: **"Out of scope: covered in the *Beyond GraphRAG* course"**, with the link
   placeholder `[LINK TO PREVIOUS COURSE]`. Learners run `load` once, before the workshop.

Arrow: EDGAR → `build_dataset.py` → Neo4j (course data).

### Zone B, centre: the LangGraph engine (the highlighted zone: "this is today")

4. **Notebooks** on top: five notebooks, one per module; the entry point for the audience.
5. **LangGraph engine**, the largest box. Inside it:
   - the building blocks as a tiny graph: *state → node → conditional edge → node → END*
   - the five patterns as small labels or chips: **Workflow · ReAct · Reflection ·
     Plan-and-execute · Memory**, with a thin arrow showing reuse (Module 3's agent runs inside
     Module 4; Module 2's agent is the one Module 5 traces)
   - a strip at the bottom: **"Python decides: routers, budgets, plan validation, numeric
     guard"**
   - **thread memory**: a small "checkpointer" box inside the engine (keeps a conversation
     across turns, by `thread_id`). It lives in LangGraph, in memory, not in Neo4j.
6. **Tools**, a layer between the engine and Neo4j, five chips:
   `semantic_search` · `fulltext_search` · `read_section` · `find_concepts` · `get_figures`.
   Caption: "the tool descriptions are the only tool prompt".
7. **LLM provider**, a box to the side of the engine: `get_llm()` → OpenAI · Azure OpenAI ·
   Anthropic · Ollama. Caption: "a setting, never chosen in pattern code; every call counted".
8. **Neo4j Agent Memory** (the Neo4j Labs library), a small box between the engine and the memory
   part of Neo4j. Caption: "behind one port; uses our model and our embeddings". It writes the
   decision traces and the extracted entities.

### Zone C, right (or bottom): Neo4j, one database with two areas

9. **Neo4j**, one large box with two regions side by side:
   - **Course data** (written by the build script, read by the tools):
     `Company → Filing → Section → Chunk` and `Company → Fact → Concept`;
     vector index and full-text index on the chunks.
     Small numbers: 5 companies · 15 annual reports · ~3,100 chunks · ~12,300 facts.
   - **Agent memory** (written during the run):
     `Trace → Step → ToolCall`, `Message → Entity`.
   - **Edges crossing between the two regions**, drawn clearly because they are the point:
     a step `RETRIEVED` and `CITED` chunks and facts, `TOUCHED` a company; the course's companies
     are also the memory's entities.
     Caption: **"One graph: from a decision to the evidence behind it in one query."**

## 4. Arrows

| From | To | Label |
|---|---|---|
| SEC EDGAR | `build_dataset.py` | fetch |
| `build_dataset.py` | Neo4j course data | load (once) |
| Notebooks | LangGraph engine | run a pattern |
| LangGraph engine | LLM provider | `get_llm()` |
| LangGraph engine | Tools | tool calls |
| Tools | Neo4j course data | vector, full-text, Cypher |
| LangGraph engine | Neo4j Agent Memory | traces, messages |
| Neo4j Agent Memory | Neo4j agent memory | writes |
| Neo4j agent memory | Neo4j course data | `RETRIEVED` · `CITED` · `TOUCHED` |

## 5. Rough sketch

```
  OUT OF SCOPE (Beyond GraphRAG)       TODAY
 ┌───────────────────────────────┐   ┌──────────────────────────────────────┐
 │ SEC EDGAR                     │   │ Notebooks (Modules 1-5)              │
 │   │ fetch                     │   └──────────────┬───────────────────────┘
 │   ▼                           │                  ▼
 │ build_dataset.py              │   ┌──────────────────────────────────────┐   ┌──────────────┐
 │   fetch → prepared files      │   │ LangGraph engine                     │──▶│ LLM provider │
 │   load  → Neo4j               │   │  state → node → edge → END           │   │ (a setting)  │
 │   (local embeddings)          │   │  Workflow·ReAct·Reflection·P&E·Memory│   └──────────────┘
 └───────────────┬───────────────┘   │  checkpointer (thread memory)        │
                 │ load              │  Python decides: routers, budgets    │
                 │                   └───────┬──────────────────┬───────────┘
                 │                           ▼                  ▼
                 │                    ┌─────────────┐   ┌────────────────────┐
                 │                    │ 5 tools     │   │ Neo4j Agent Memory │
                 │                    └──────┬──────┘   └─────────┬──────────┘
                 ▼                           ▼                    ▼
 ┌────────────────────────────────────────────────────────────────────────────────────┐
 │ Neo4j                                                                              │
 │  Course data                                   Agent memory                        │
 │  Company → Filing → Section → Chunk   ◀──────  Trace → Step → ToolCall             │
 │  Company → Fact → Concept              RETRIEVED · CITED · TOUCHED                 │
 │  vector + full-text indexes                    Message → Entity                    │
 └────────────────────────────────────────────────────────────────────────────────────┘
```

## 6. Style

- The out-of-scope zone visibly muted (grey, dashed border); the LangGraph engine visibly
  highlighted (accent colour): the eye should go to the engine first, then to Neo4j.
- Neo4j drawn as one box with two regions, not two databases: that is the message.
- No more text than the labels above; the speaker explains the rest. If space is short, drop the
  numbers in the course-data region and the tool names (keep "5 tools").
- If the output is Marp, use the `image-full` layout for a rendered diagram, or build it with
  HTML/CSS boxes on a plain slide. Footer as in the main deck.

## 7. Optional reuse

The same picture can come back at Module 5 with the agent-memory region and the Neo4j Agent
Memory box highlighted and the rest muted, to show where the traces land.
