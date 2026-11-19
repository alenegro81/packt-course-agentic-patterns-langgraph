# ADR 0006: Reusable parts in `src/`, wiring in the notebook; tools return text and objects

- **Status:** accepted
- **Date:** 2026-11-19
- **Module:** cross-cutting (decided for Module 2; applies to Modules 2-5)

## Context

Module 1 kept graph composition in the notebook and only utilities in `src/` (instructor's
decision, 2026-10-31). From Module 2 on, pieces are reused: Module 3 adds a reviewer to the 2b
agent, Module 4 v3 runs a guarded ReAct loop per sub-question, and every module needs the same
question analysis and honest endings that Module 1 defined in its notebook, where nothing can
import them. CLAUDE.md also asks for a unit test on every router and guard, which code in a
notebook cannot have.

The 2b agent needs the tools' results as objects (to drop chunks seen in an earlier round and to
keep evidence for Module 3's checks), while the model and `create_agent` need text.

## Decision

1. **Reusable parts live in `src/`, graph wiring in the notebook.** State, schemas, prompts,
   nodes, routers and guards go in `m{N}_*/` (or `common/` when several modules use them);
   `StateGraph`, `add_edge` and `compile` stay in the notebook, where wiring is the lesson. The
   notebook shows imported code with `notebook.show_source`, so there is one copy. A later module
   rewires the graph from imported nodes plus its own.
2. **Module 1's shared pieces moved to `common/`:** `QueryAnalysis`, `ANALYSE_PROMPT` and
   `analyse` to `common/analysis.py`; `GroundedAnswer`, `status_of`, `decline` and
   `insufficient_message` to `common/answers.py`. The Module 1 notebook imports and shows them.
3. **Tools return `(content, artifact)`** (`@tool(response_format="content_and_artifact")`): the
   model reads `ToolResult.render()`, the code keeps the `ToolResult` (`items`: chunks and
   figures as objects; `notes`: errors and hints). Tools never raise for a model mistake (a
   company or year outside the data, bad Lucene syntax): it comes back as a note.
4. **Citation handles are readable refs** (`RetrievedChunk.ref`: `WMT FY2024 10-K Item 7 #0123`;
   `ReportedFact.ref`: `WMT FY2025 NetIncomeLoss`), not the opaque chunk ids.

## Alternatives considered

- *Everything in the notebook, as in Module 1:* Module 3 could not import the 2b nodes, and the
  routers and guards would go untested.
- *Everything in `src/`, `build_*` functions included:* the notebook would only call functions
  and lose the wiring lesson.
- *Notebook and `src/` copies of the same code:* the copies drift.
- *Tools that return text only:* the 2b execute node would have to parse text to deduplicate and
  to keep evidence.

## Consequences

- `prebuilt.py` and `extended/graph.py` from the original Module 2 checklist are not written:
  `create_agent` is one call in the notebook, and the 2b graph is wired there.
- The same tool works in `create_agent`, the 2a loop and the 2b execute node; `ToolMessage.artifact`
  is a LangChain feature learners meet along the way.
- `GroundedAnswer`'s citation description is now generic ("its label in square brackets"), so
  Module 1's `[F1]`/`[C2]` labels and Module 2's refs both fit.
