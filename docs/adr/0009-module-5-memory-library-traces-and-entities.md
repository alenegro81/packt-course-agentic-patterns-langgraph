# ADR 0009: Module 5: Neo4j Agent Memory as the main implementation; traces and entities, no skills

- **Status:** accepted
- **Date:** 2026-11-28
- **Module:** Module 5 (Agentic memory)

## Context

The outline planned four kinds of memory built by hand (working, thread, a ContextGraph trace
[S5.3], playbooks on LangGraph `Store` [S5.5]), with `neo4j-agent-memory` "tested against" them,
extraction and enrichment off [S5.4]. The goal for Module 5 changed: use the library to show how a
system traces an agent's decisions, show the result in the graph, and show entity extraction.

What the library offers (read from the 0.8.0 source; MIR wrapped 0.5):

- Reasoning memory: `ReasoningTrace -[:HAS_STEP]-> ReasoningStep {thought, action, observation}`,
  `ToolCall` nodes, `:Tool` statistics, `:TOUCHED` edges from a step to an entity, a structured
  `TraceOutcome {success, summary, error_kind, metrics}`, `get_similar_traces`.
- Long-term memory: POLE+O entities, relations, facts, preferences; extraction by a spaCy →
  GLiNER2.5 → LLM pipeline or any one of them, with built-in domain schemas (`business`).
- `schema.adopt_existing_graph(...)`: adds `:Entity` and the library's `id` / `type` / `name` to
  nodes of an existing graph, so library writes link to them.
- Pluggable `LLMProvider` / `StructuredExtractor` / `EmbeddingProvider` protocols. Base
  dependencies are `neo4j` and `pydantic` only.
- No skill or procedural feature (`ProceduralMemory` is an alias of `ReasoningMemory`);
  observations and reflections are NAMS-only (hosted).
- Async only. The course is sync (Module 4 dropped `asyncio`).

## Decision

1. **The library is the main implementation** of the episodic trace and of entity memory. The
   hand-built ContextGraph [S5.3] and the `Store` playbooks become one "build vs adopt" slide.
2. **Skill distillation (procedural memory, [S5.5]) is out of Module 5 for now.** The honest
   evaluation [S5.6] stays as the closing slide.
3. **Traced agent: Module 2's extended ReAct.** Its strategy / execute / evaluate nodes map one to
   one onto reasoning steps. Plan-and-execute v3 may follow with a sequential `execute` whose state
   update carries its tool calls.
4. **Tracing from outside the graph:** `run_traced` consumes `app.stream(stream_mode="updates")`
   and writes one `ReasoningStep` per node update. Nodes and wiring are unchanged; trace failures
   are logged, never raised.
5. **`MemoryPort`** is the only module that imports `neo4j_agent_memory`: sync methods over an
   event loop on a background thread (also works under Jupyter's running loop). `backend="bolt"`
   is set explicitly (left unset, the library switches to the hosted service when
   `MEMORY_API_KEY` is in the environment), and the library's own `.env` reading is off.
6. **Our providers, not the library's:** an LLM adapter over `get_llm()` (structured output, run
   config callbacks so `CallMeter` counts the library's calls) and an embedding adapter over the
   course's fastembed model. No library extras; no torch.
7. **Extraction:** LLM extractor only, **`poleo` ontology** (amended: `business` labels every
   extracted company `:Company`, mixing segments and competitors into the course's companies),
   over the question and the answer stored as conversation messages. The library runs either
   extraction or explicit mentions on a message, not both, so the port adds
   `(:Message)-[:MENTIONS {source: 'analysis'}]->(:Company)` by ticker for the companies `analyse`
   resolved. GLiNER and spaCy may be an optional cell.
8. **`:Company` nodes are adopted as `:Entity {type: ORGANIZATION}`** by a separate, reversible
   setup step (`adopt_companies` / `unadopt_companies`), so a trace reaches the filings and chunks
   in one graph.
9. **Our edges next to the library's:** `(:ToolCall)-[:RETRIEVED]->(:Chunk|:Fact)`,
   `(:ReasoningStep)-[:CITED]->(:Chunk|:Fact)`, and `(:ReasoningStep)-[:TOUCHED]->(:Company)` by
   ticker (the library's `touched_entities` matches by name and type). Steps also get `node` and
   `duration_ms` properties (the library's `metadata` is a JSON string, not queryable).
   `CallRecord` gains `refs` (the evidence refs a call returned) in Module 2 and in Module 4 v3,
   so evidence links to the call that found it.
10. **Thread memory:** `InMemorySaver` with the course's state types (`QueryAnalysis`,
    `RetrievedChunk`, `ReportedFact`) registered for deserialisation (`thread_checkpointer()`); a clarification turn when `analyse` finds no company, one node (LLM
    call + `interrupt()`, re-billed on resume) vs two nodes (`clarify`, `await_user`).
    `run_traced` uses the library's `session_id` as the `thread_id` (overridable) and traces a
    resumed run as a new trace. One question is one thread: a new question on the same thread
    would add its attempts and evidence to the old ones through the reducers.
11. **Working memory [S5.1]:** recap only; the evidence ledger with handles is dropped.
12. **Writes:** the library's synchronous writes (workshop scale); buffered writes on a slide.
13. **Pin `neo4j-agent-memory==0.8.0`.**

## Amendment (2026-12-18): three ideas; the thread as a conversation, no clarification turn

The instructor found the module's structure did not work: the clarification turn (pause for the
user in the middle of a run) made no sense as the way into thread memory. Module 5 now presents
three ideas: **the state** (the running memory of one run, passed from node to node), **the
checkpointer** (a conversation of several turns), and **agentic memory** (a trace of the agent's
decisions and knowledge extracted from the conversation, with their reuse described but not
built). This replaces decisions 10 and 11:

- **10'. Thread memory is a conversation.** `m5_memory/conversation.py`:
  `ConversationState {messages (add_messages), question, status}`, `START → rewrite → research →
  END`, compiled with `thread_checkpointer()`. `rewrite` makes a follow-up stand alone from the
  last `HISTORY_MESSAGES` messages (no model call on the first message of a thread, `is_follow_up`);
  `research(state, *, run)` runs the agent through an injected `run(question) -> final state` and
  appends its answer. The agent runs with a fresh state every turn: the thread keeps the
  conversation, not the research (its reducers would pile up evidence across questions). The
  agent, invoked inside a node, is checkpointed per invocation under its own namespace, so its
  types stay registered in `thread_checkpointer()`. A rewrite node, not the conversation passed
  into `analyse`, so Modules 1-4 do not change (one more call per follow-up). The clarification
  code (`analyse_or_clarify`, `clarify`, `await_user`, `clarify_and_wait`), `thread.py`,
  `run_traced(resume=)`, `interrupt_text` and the `awaiting_user` outcome are deleted;
  `interrupt()` is one sentence in the notebook. A question with no company is declined by Module
  2's `decline` and resolved by the user's next turn.
- **11'. The state is shown, not recapped:** Module 2's agent streamed on q4, one row per node
  (keys written, attempt log, evidence, knowledge length, `next`), and a node called by hand. The
  trace (5.4) is introduced as that same update stream written down, on the same question.
- **Tracing a conversation:** `run_traced` (no `thread_id` of its own now) can be the `run` of the
  conversation's `research` node; each turn is a trace in the conversation's session, recording
  the rewritten question. That is the module's exercise.
- **Reuse** (playbooks from similar traces, entities as context, audit queries for tuning) is a
  markdown section before the exercise, closing with [S5.6]. The notebook keeps four audit
  queries (`TRACES`, `WHY_STOPPED`, `RETRIEVED_NOT_CITED`, `CITED_SOURCES`); the others stay in
  `queries.py`.

## Alternatives considered

- Library as a side comparison, extraction off (the original plan): keeps control, but does not
  show what the library does, which is the point of the module now.
- A `traced(node)` wrapper per node: exact node timing, but changes the wiring and the nodes'
  callers. The stream consumer needs neither.
- spaCy + GLiNER pipeline: local and free, but needs torch and model downloads in a live workshop.
- Separate `:Entity` nodes matched by name: leaves the domain graph untouched but breaks the
  one-hop path from a trace to the filings.
- Skills as library `Fact`s: a fact is a subject–predicate–object triple, not a skill.

## Consequences

- The trace schema is the library's (a Labs project, no API stability guarantee); a breaking
  change is a one-file fix in `port.py`.
- Adoption changes ADR-0004's `:Company` nodes (extra label and properties) until undone.
- Plan-and-execute v3 cannot be traced at tool-call level without a change to its state update.
- The brief and outline no longer promise procedural memory as a hands-on part.
- The library shares the `:Fact` label and the `fact_id` constraint name with the course graph
  (same definition, so no conflict); its statistics would count the course's XBRL facts as memory
  facts. The course does not use library facts.
- `MemoryPort.clear()` deletes every library node except adopted companies and the library's
  `SchemaMigration` bookkeeping.
