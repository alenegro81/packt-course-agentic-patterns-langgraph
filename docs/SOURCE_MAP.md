# Source map — where each course example comes from

The examples in [COURSE_OUTLINE.md](COURSE_OUTLINE.md), traced to the four projects they were
extracted from. Code may be copied from all four, then adapted for teaching
([ADR-0002](adr/0002-source-reuse.md)); the dataset is SEC EDGAR only
([ADR-0001](adr/0001-sec-edgar-dataset.md)). For each one: where it lives, what it shows, a trimmed excerpt, and how to cut it
down for teaching. Excerpts are trimmed (logging and domain detail removed) but keep the original
logic; blocks marked **distilled** are rewritten in teaching form and say what they simplify.

## Source projects

| Key | Project | Path | What it contributes | Status / notes |
|---|---|---|---|---|
| `bgr` | Beyond GraphRAG (previous Packt course) | `~/Dropbox/prj-graphaware/packt-course-beyond-graphrag` | Clean, teaching-grade versions: baseline RAG, the Module 2 agent loop, two-pass extraction with reflection, tool docstrings, course layout, Marp slides | Already Packt material; the most reusable |
| `grb` | graphrag-benchmark | `~/Dropbox/prj-graphaware/graphrag-benchmark` | Production versions: the classic two-phase engine, the Sharadar analyst (compact plan → execute → answer → reflect), the advanced engine (planner + sub-question subgraph), the ContextGraph trace, playbook curators, playbook evaluation | GraphAware rights: code may be copied (ADR-0002). Its EDGAR client is the base of Module 0 (ADR-0001) |
| `nlq` | nlq | `~/Dropbox/prj-graphaware/nlq` | Plan-and-execute v1 (tutorial) and v2 (knowledge + replan feedback), dynamic Cypher tools from JSON | GraphAware rights: code may be copied (ADR-0002). Some notebook comments are in Italian |
| `mir` | Make It Right | `~/Dropbox/my-projects/mir` | The most rigorous versions: interrogation subgraph (ADR-0052), reflection routing, structured-output tool steps, MemoryPort over `neo4j-agent-memory`, human-in-the-loop intake, deliberation | GraphAware rights: code may be copied (ADR-0002). Domain rules (bitemporal `as_of`, blinding, P1–P7) are out of scope for the course and must be stripped |

**Lineage worth telling on stage.** The ideas moved between these projects in this order: `bgr`'s
Module 2 loop and the `grb` classic engine (strategy → tools → grade → answer → reflect); `mir`
adopted that loop, found it failed on ten-year questions, and replaced it with a planner-led
subgraph (ADR-0052); `grb` then ported the `mir` subgraph back as the Sharadar analyst ("adapted
from MIR's interrogation subgraph", `sharadar_analyst_schemas.py` docstring) and scaled it into the
advanced engine. `nlq` is the independent plan-and-execute line, starting from the LangGraph
tutorial.

**Versions in use:** LangGraph 1.0.5–1.2.11 and LangChain 1.x across all four projects. Target
LangGraph ≥ 1.2 for the course.

---

## Segment 1 — The fixed workflow

### [S1.1] One-shot RAG as four functions (the "before")

- **Where:** `bgr` `src/financial_advisor/qa/baseline.py` (`embed_question`, `retrieve_chunks`,
  `build_context`, `generate_answer`, `ask`)
- **Shows:** a workflow is functions plus data passed between them. The module docstring says it
  outright: "Deliberately naive: a single vector search feeds a single LLM call… motivating the
  agentic loop."

```python
def ask(question: str, k: int = 5) -> str:
    """Convenience wrapper chaining embed → retrieve → generate for non-notebook use."""
    chunks = retrieve_chunks(embed_question(question), k=k)
    return generate_answer(question, chunks)
```

- **Adapt:** keep as is; it is the starting cell. The hands-on turns it into a `StateGraph`
  (distilled below).

```python
# distilled: the same pipeline as a graph; the elements to name are in the comments
class RagState(TypedDict):                      # 1. state: declared keys only
    question: str
    chunks: list[dict]
    answer: str

def retrieve(state: RagState, k: int) -> dict:  # 2. node: state in, partial update out
    return {"chunks": retrieve_chunks(embed_question(state["question"]), k=k)}

def generate(state: RagState) -> dict:
    return {"answer": generate_answer(state["question"], state["chunks"])}

def route_after_retrieve(state: RagState) -> str:  # 3. routing: read only, never write
    return "generate" if state["chunks"] else END

g = StateGraph(RagState)
g.add_node("retrieve", partial(retrieve, k=5))     # 4. dependencies via partial
g.add_node("generate", generate)
g.add_edge(START, "retrieve")                      # 5. edges
g.add_conditional_edges("retrieve", route_after_retrieve, ["generate", END])
g.add_edge("generate", END)
app = g.compile()                                  # 6. compile, then invoke / stream
```

### [S1.2] Nodes as standalone functions, wired with `partial`

- **Where:** `bgr` `src/financial_advisor/agent/nodes.py` (module docstring) and `agent/graph.py`
  (`build_agent`)
- **Shows:** "Each node is a plain function of (state, ...) -> partial state update, kept
  independent of LangGraph so they can be called directly in a notebook to inspect one step at a
  time. Wiring (binding the model, connecting edges) happens in agent.graph."

```python
graph.add_node(
    "retriever_strategy",
    partial(retriever_strategy_node, model_with_tools=model_with_tools, strategy_prompt=strategy_prompt),
)
graph.add_node("call_tools", call_tools_node)
```

- **Adapt:** use this as the house style for the whole course: every node can be unit-tested and
  run in a notebook cell without the graph.

### [S1.3] Decide in the node, route by reading `next`

- **Where:** `grb` `agent/sharadar_analyst/sharadar_analyst_graphs.py`; `mir`
  `src/mir/agents/interrogation/graph.py` (`build_plan_execute_graph`, the two-node linear slice,
  and `build_interrogation_graph`)
- **Shows:** the whole routing table in five lines; nodes write `next`, edges only read it.
  `mir` closes over dependencies (tools, ledger, budget, counter) instead of using `partial`:
  "dependencies are closed over, not in state".

```python
workflow.add_edge(START, "plan")
workflow.add_conditional_edges("plan", lambda s: s["next"], ["execute", "finalise"])
workflow.add_edge("execute", "answer")
workflow.add_conditional_edges("answer", lambda s: s["next"], ["answer", "reflect", "finalise"])
workflow.add_conditional_edges("reflect", lambda s: s["next"], ["execute", "answer", "finalise"])
workflow.add_edge("finalise", END)
```

- **Adapt:** contrast with `bgr`'s named routing functions (`evaluate_retrieval_edge`) that also
  enforce caps. Both are valid; the `next` style keeps every decision in a node, where it can be
  logged.

### [S1.4] Two LangGraph state gotchas

- **Where:** `grb` `CLAUDE.md` (advanced engine section) and `docs/architecture/advanced-question-answering.md`
  ("Known limits")
- **Shows:** "LangGraph keeps only state keys declared in `advanced_question_answering_state.py`
  and ignores state changes made in routing functions: declare new keys, and decide in nodes."
- **Adapt:** one slide plus a 3-line live demo: write a key from a router, show that it is gone.

### [S1.5] A deterministic router: Python picks the branches

- **Where:** `mir` `src/mir/agents/planner.py` (module docstring); `src/mir/agents/pipeline.py`
- **Shows:** "Deterministic Python, not an LLM call… an LLM call here would have nothing to
  exercise judgement over, only a data-sufficiency check Python already does better and
  deterministically." The pipeline is a fixed workflow (six sub-agents → card → deliberation →
  report) where only the *selection* of sub-agents varies.
- **Adapt:** a slide on "router ≠ agent": a branch chosen by a data check is still a workflow.

### [S1.6] When not to use a graph

- **Where:** `mir` `src/mir/agents/deliberation.py` (module docstring)
- **Shows:** "a small, bounded number of sequential LLM calls with no branching decided by the
  graph itself (`max_rounds` is a plain Python loop bound, not a conditional edge), so a compiled
  graph would add ceremony without adding anything a `for` loop does not already give this shape."
- **Adapt:** a closing slide for segment 1.

---

## Segment 2 — ReAct

### [S2.1] Prebuilt ReAct agents, old and new API

- **Where:** `nlq` `notebooks/sara/Agent_with_dynamic_tools.ipynb` (`create_react_agent` from
  `langgraph.prebuilt`); `nlq` `notebooks/alessandro/04_test_planner.ipynb` (`create_agent` from
  `langchain.agents`)

```python
# older notebooks
agent_executor = create_react_agent(model, tools, prompt=agent_prompt)
# LangChain 1.x
agent_executor = create_agent(model, neo4j_tools, system_prompt=AGENT_SYSTEM_PROMPT)
result = agent_executor.invoke({"messages": [("user", task)]})
answer = result["messages"][-1].content
```

- **Adapt:** show only `create_agent` in code; mention the older name because learners will find
  it in tutorials.

### [S2.2] The hand-written tool loop, with the guards real use needed

- **Where:** `grb` `agent/sharadar_analyst/sharadar_analyst_nodes.py` (`run_sub_question`)
- **Shows:** the canonical loop (`bind_tools` → `AIMessage.tool_calls` → `ToolMessage`) plus
  four guards: an LLM-call budget, a cap on calls per round, duplicate detection by
  `(name, sorted args)`, and unknown tools answered with an error message rather than an exception.
  The loop ends when the model makes no tool call.

```python
model = ctx.model.bind_tools(SHARADAR_DATA_TOOLS)
messages = [SystemMessage(EXECUTOR_PROMPT.format(...)), HumanMessage(human)]
seen: set = set()
for _ in range(ctx.budget.max_tool_rounds_per_sub_question):
    if not ctx.counter.spend(reserve=ctx.downstream_reserve()):
        result.stopped_because = "llm_budget"
        return result
    ai = model.invoke(messages)
    messages.append(ai)
    calls = getattr(ai, "tool_calls", None) or []
    if not calls:                                   # no tool call = the model is done
        result.stopped_because = "done"
        return result
    for i, call in enumerate(calls):
        name, args = call.get("name", ""), call.get("args") or {}
        key = (name, json.dumps(args, sort_keys=True, default=str))
        if i >= ctx.budget.max_calls_per_round:
            content = "Skipped: too many calls in one round."
        elif key in seen:
            content = "Duplicate call: its result is above."
        elif name not in _DATA_TOOL_NAMES:
            content = f"Unknown tool '{name}'."
        else:
            seen.add(key)
            out = run_data_tool(name, args, ctx.tools)
            handles = ctx.ledger.register(out.items)   # results become citable evidence
            content = out.render(handles)
        messages.append(ToolMessage(content=content, tool_call_id=call.get("id") or f"call_{len(messages)}"))
result.stopped_because = "tool_budget"
```

- **Adapt:** first show it with no guards (10 lines), run a question that loops, then add the
  guards one at a time. Keep `stopped_because`: it is the honest exit reason.

### [S2.3] Tool docstrings are the only tool prompt

- **Where:** `bgr` `src/financial_advisor/agent/tools.py` (every `@tool`), and the comment at the
  top of `agent/prompts.py`; `bgr` `docs/adr/0006-tool-docstrings-as-sole-prompt-source.md`
- **Shows:** each docstring states the source, its coverage, when to use the tool and when *not*
  to. The strategy prompt carries only sequencing hints. Lesson from a real bug: the old static
  prompt "always described get_executives even when Module 2's agent didn't have it bound."

```python
@tool
def get_executives(company_id: str) -> list[dict]:
    """Look up a company's executives and board members, with bio and career history elsewhere.

    Source: Wikidata — a crowdsourced structured knowledge base, queried via SPARQL — not the
    filing text. Coverage can be incomplete... Prefer this over semantic_search/fulltext_search
    for any people question.
    """
```

- **Adapt:** use the `bgr` module pattern `MODULE_N_TOOLS` + `MODULE_N_STRATEGY_PROMPT` so each
  segment's agent gets exactly the tools it is told about.

### [S2.4] Dynamic tools from a JSON catalogue of Cypher queries

- **Where:** `nlq` `notebooks/alessandro/04_test_planner.ipynb` (`_make_tool`,
  `_build_tools_summary`) and `notebooks/alessandro/tool_definitions.json`; an earlier version
  using `inspect.Signature` in `notebooks/sara/Agent_with_dynamic_tools.ipynb`

```python
_TYPE_MAP = {"string": str, "integer": int, "number": float, "boolean": bool}

def _make_tool(defn: dict) -> StructuredTool:
    fields = {
        p: (Annotated[_TYPE_MAP.get(s.get("type", "string"), str) | None,
                      Field(description=s.get("description", ""))], None)
        for p, s in defn.get("parameters", {}).items()
    }
    args_schema = create_model(f"{defn['name']}_Args", **fields) if fields else None

    def _impl(**kwargs) -> str:
        with driver.session(database="spine") as session:
            rows = session.run(defn["query"], kwargs).data()
        return json.dumps(rows, default=str)

    _impl.__name__, _impl.__doc__ = defn["name"], defn["description"]
    return tool(_impl, args_schema=args_schema) if args_schema else tool(_impl)
```

```json
{"name": "get_person_details_by_exact_name",
 "description": "Use this tool only when the full, exact name of the person is known with certainty. ... If the name might be partial or approximate, use get_person_details_by_unsure_name instead.",
 "query": "MATCH (p:Person) WHERE p.fullName = $name RETURN DISTINCT p{.*}",
 "parameters": {"name": {"type": "string", "description": "The exact full name of the person (e.g. 'John Doe')."}}}
```

- **Adapt:** a strong demo: adding a tool means adding a JSON entry. Rewrite the catalogue for the
  course dataset (the `spine` database holds person and address data and is not shareable).
  Discuss the risk: the description *is* the routing logic, so pairs of tools need explicit
  "use X instead" cross-references.

### [S2.5] Extended ReAct: a five-node graph (teaching version)

- **Where:** `bgr` `src/financial_advisor/agent/graph.py` (`build_agent`), `agent/nodes.py`,
  `agent/state.py` (`AgentState`, `RetrievalGrade`, `AnswerGrade`)
- **Shows:** one ReAct turn split into nodes; an optional node inserted by a flag (`dedup=True`)
  without changing the earlier modules' graph shape.

```
retriever_strategy -> call_tools -> [deduplicate_chunks] -> evaluate_retrieval
                                                        --retry--> retriever_strategy
                                                        --continue--> generate_answer
generate_answer -> evaluate_answer --retry_answer--> generate_answer
                                    --retry_retrieval--> retriever_strategy
                                    --end--> END
```

```python
class RetrievalGrade(BaseModel):
    sufficient: bool
    growing_knowledge: str = Field(description=(
        "The complete, self-contained knowledge base needed to answer the question ... this "
        "replaces what the answer generator sees, the raw chunks are not passed forward."))
    feedback: str = Field(default="", description=(
        "If not sufficient: exactly what's missing and which tool/query/document to try next — "
        "only from the tools actually available to this agent"))
```

- **Adapt:** this is the base code for 2b. It is already course-quality; reuse it nearly as is.

### [S2.6] Production strategy node: thinking template, attempt log, fallback

- **Where:** `grb` `agent/advanced_question_answering/retrieval_nodes.py`
  (`retriever_strategy_agent_node`, `retriever_tools_call`, `evaluate_document_grade`),
  `retrieval_helpers.py` (`get_previous_attempts_summary`), prompts `prompts/strategy.md` and
  `prompts/grader.md`; graph in `advanced_question_answering_graphs.py` (paths updated
  2026-11-19: the files moved under `advanced_question_answering/`)
- **Shows:**
  - a `<thinking>` template (MISSING / WHAT WE HAVE / PREVIOUS ATTEMPTS / MY APPROACH / EXPECTED
    OUTCOME / STRATEGY DETAIL) produced before the tool calls, parsed out with a regex, and shown
    to the model in the next iteration and to the grader;
  - a one-line-per-call attempt log (`tool, args, retrieved_docs, names of docs returned`) instead
    of raw tool messages;
  - "Never repeat the exact same (tool, document, query) triple" and a forced change of approach
    after two failures;
  - a fallback when the model makes no tool call: `vector_retrieval(question, top_k=25)`;
  - a third route out of grading, `fetch_documents`, back to the data-loading node when the
    failure is missing documents rather than a bad query (allowed once).
- **Adapt:** too long to show whole (the prompt alone is 80 lines). Show the thinking template and
  the attempt-log function; use them to extend the `bgr` strategy node.

### [S2.7] The grader must know which tools exist

- **Where:** `bgr` `src/financial_advisor/agent/prompts.py` (`RETRIEVAL_GRADING_PREAMBLE_TEMPLATE`
  and the comment above it, `build_retrieval_grading_system_prompt`)
- **Shows:** a grader that cannot see the tool catalogue asks for "SEC EDGAR", "3M's Wikipedia
  page" or "Bloomberg/CRSP", which the agent cannot call, and burns every retry. Fix: build the
  grader's system prompt from the same tool list as the strategy prompt, and require that
  `sufficient` agrees with the feedback ("no further queries would help" means `sufficient=True`).

```python
def build_retrieval_grading_system_prompt(tools: list) -> str:
    tool_descriptions = "\n\n".join(f"- {t.name}: {t.description}" for t in tools)
    return RETRIEVAL_GRADING_PREAMBLE_TEMPLATE.format(tool_descriptions=tool_descriptions)
```

- **Adapt:** a strong live demo: run the grader without the catalogue, then with it.

### [S2.8] Tool steps as structured output (no native tool calling) — optional extension

- **Where:** `mir` `src/mir/agents/interrogation/nodes.py` (`_LlmExecutorStep`, `step_to_call`,
  `_run_loop`); prompt `prompts/interrogation/executor.md`
- **Shows:** each turn is one typed object (`reasoning`, `action`, `tool`, then flat optional
  argument fields). Python builds the arguments, keeps only those the chosen tool accepts, rejects
  tools not allowed for this sub-question, and skips duplicate calls. The model sees a rendered
  *digest* of results so far, not a message history. Flat optional fields instead of an arguments
  dict "because providers' structured-output modes handle these reliably".

```python
class _LlmExecutorStep(BaseModel):
    reasoning: str
    action: str  # "call_tool" | "done"
    tool: ToolName | None = None
    query: str | None = None
    k: int | None = None
    form_type: str | None = None
    fiscal_year: int | None = None
    passage_id: str | None = None
    # ... one optional field per possible argument

def step_to_call(step, known_ids, ledger, accepted: set[str]) -> ToolCall:
    arguments = {f: getattr(step, f) for f in _ARG_FIELDS
                 if getattr(step, f) is not None and f in accepted}
    # `accepted` drops stray fields the model filled from habit
    return ToolCall(tool=step.tool, arguments=arguments)
```

- **Adapt:** present as "ReAct without tool calling": useful with models or providers whose tool
  calling is weak, and when you want the reasoning field enforced. Strip the passage-id
  resolution.

---

## Segment 3 — Reflection

### [S3.1] One bounded reflection pass, merged in Python

- **Where:** `bgr` `src/financial_advisor/extraction/entities.py` (`extract_entities`,
  `_apply_reflection`, `_restrict_resolved_strings_to_settled_entities`); prompts in
  `extraction/prompts.py` (`REFLECTION_SYSTEM_PROMPT`, `build_reflection_prompt`); decision in
  `bgr` `docs/adr/0007-extraction-generic-recognisedentity.md` ("reflection is a single extra
  pass, not a loop")
- **Shows:** call A extracts; call B gets the source text and A's list and returns only additions
  and coreference corrections; Python merges them and enforces what the prompt asked but the model
  sometimes ignored.

```python
first_pass = model.with_structured_output(EntityExtractionResult).invoke(
    [{"role": "system", "content": ENTITY_SYSTEM_PROMPT},
     {"role": "user", "content": build_entity_prompt(chunk.page_content)}])
reflection = model.with_structured_output(EntityExtractionResult).invoke(
    [{"role": "system", "content": REFLECTION_SYSTEM_PROMPT},
     {"role": "user", "content": build_reflection_prompt(chunk.page_content, first_pass.entities)}])
merged = _apply_reflection(first_pass.entities, reflection.entities)
return EntityExtractionResult(entities=_restrict_resolved_strings_to_settled_entities(merged))
```

- **Adapt:** the cleanest way to introduce the two-call idea, because it involves no graph at all.
  The backstop function is a good discussion point: "despite the prompt saying exactly this, the
  model has been observed violating it".

### [S3.2] Three-way answer grading

- **Where:** `bgr` `agent/state.py` (`AnswerGrade`), `agent/nodes.py` (`evaluate_answer_node`,
  `evaluate_answer_edge`), `agent/prompts.py` (`build_answer_grading_prompt`); production
  version in `grb` `agent/question_answering_nodes.py` (`reflection_node`, `evaluate_reflection`)
  with `ReflectionGrade` in `agent/question_answering_state.py`

```python
class AnswerGrade(BaseModel):
    accepted: bool
    next_action: Literal["retry_answer", "retry_retrieval", "end"] = Field(description=(
        "'end' if accepted. If not accepted: 'retry_answer' when the growing knowledge already "
        "has what's needed but the answer failed to use it correctly; 'retry_retrieval' when "
        "information the question requires is genuinely missing from the growing knowledge."))
    feedback: str = ""

def evaluate_answer_edge(state: AgentState) -> str:
    if state.get("answer_attempts", 0) >= MAX_ANSWER_ATTEMPTS:
        return "end"
    action = state.get("answer_next_action", "end")
    return action if action in {"retry_answer", "retry_retrieval", "end"} else "end"
```

- **Extra in `grb`:** a string heuristic flags "I don't know"-style answers before the review
  ("Answer claims insufficient information, please check…"); the prompt spells out *Case A,
  retrieval problem* vs *Case B, answer problem*; `ReflectionGrade` also returns
  `valuable_context` (confirmed figures to keep across retries) and `thinking_process`
  (later read by the playbook curator, segment 5).
- **Adapt:** use `bgr` as is. The `grb` fields are the bridge to memory: "the reviewer's reasoning
  is what the system learns from later."

### [S3.3] Verdict + pure routing function (teaching size)

- **Where:** `grb` `agent/sharadar_analyst/sharadar_analyst_schemas.py` (`LlmReflection`,
  `ReflectionAction`), `sharadar_analyst_prompts.py` (`REFLECT_PROMPT`),
  `sharadar_analyst_nodes.py` (`route_reflection`, `reflect_node`)
- **Shows:** five actions; the prompt states the retries left ("Do not ask for a retry that is not
  left"); the routing function is pure and enforces the budget; schema docstring: "LLM-facing
  schemas put the decision field last, so the model reasons before it decides."

```python
class LlmReflection(BaseModel):
    feedback: str = Field(description="What is wrong or missing, and what to retrieve or change")
    covered: List[str] = Field(default_factory=list)
    missing: List[str] = Field(default_factory=list)
    action: ReflectionAction          # accept | accept_partial | retry_retrieval | retry_answer | give_up
```

- **Adapt:** the reference implementation for segment 3's hands-on.

### [S3.4] The same, hardened (async, stamped, repaired verdicts)

- **Where:** `mir` `src/mir/agents/interrogation/synthesis.py` (`reflect`, `Routing`,
  `route_reflection`); prompt `prompts/interrogation/reflector.md`
- **Shows:** the reflect call is skipped when the budget is gone (the draft stands); a malformed
  verdict (`accept_partial` with no coverage) is repaired, not raised; and the budget-refusal rules:

```python
def route_reflection(draft, verdict, *, retrievals_left: int, answers_left: int) -> Routing:
    """Pure. Retry budgets are enforced here, never by the model. When a retry is refused for
    budget, the draft is finalised honestly: an incomplete draft with a stated coverage becomes
    PARTIAL; a draft the reviewer doubted with no stated gap is kept as the synthesiser judged it
    (an unspecific doubt is not grounds to discard cited work). An insufficient draft stays
    insufficient."""
```

- **Also:** the reflector is told what retrieval can reach, so it stops asking for sources that do
  not exist (ADR-0052, Session 33 amendment); the same lesson as [S2.7].
- **Adapt:** show only the docstring and the `exhausted()` helper; unit-test `route_reflection`
  live. A pure function is easy to test, which is part of the point.

### [S3.5] A deterministic check acting as the reviewer

- **Where:** `mir` `src/mir/agents/interrogation/synthesis.py` (`_validate_draft`) and
  `graph.py` (`answer` node); `grb` `agent/sharadar_analyst/sharadar_analyst_nodes.py`
  (`check_draft`, `answer_node`)
- **Shows:** a Python guard (every number in the answer must appear in the cited evidence; every
  citation must exist) returns a `problem` string instead of raising; the graph turns it into one
  bounded retry with the problem as feedback, then gives up honestly.

```python
if draft.problem is not None:
    if retries < budget.max_answer_retries:
        return {**out, "feedback": draft.problem, "answer_retries": retries + 1, "next": "answer"}
    return {**out, "final": _insufficient(), "next": "finalise"}
```

- **Adapt:** a simplified guard (regex the numbers, check each against the evidence text) is
  enough for teaching; the full `numeric_guard.py` handles scales and rounding and is too long.

---

## Segment 4 — Plan-and-execute

### [S4.1] v1: the tutorial loop

- **Where:** `nlq` `notebooks/sara/Agent_with_dynamic_tools.ipynb` (also
  `Plan_and_execute_query_testing.ipynb`, `Plan_and_execute_complex_query_testing.ipynb` for test
  runs)
- **Shows:** `PlanExecute` state with `past_steps: Annotated[List[Tuple], operator.add]`; a planner
  with explicit chaining rules; a ReAct sub-agent that executes step 1 only; a replanner returning
  `Union[Response, Plan]`.

```python
class Act(BaseModel):
    action: Union[Response, Plan] = Field(description=(
        "Use Response if you have enough information to answer. "
        "Use Plan if more tool calls are needed."))

async def agent_node(state: PlanExecute) -> dict:
    plan = state["plan"]
    plan_str = "\n".join(f"{i+1}. {s}" for i, s in enumerate(plan))
    task = f"For the following plan:\n{plan_str}\n\nYou are tasked with executing step 1: {plan[0]}."
    response = await agent_executor.ainvoke({"messages": [("user", task)]})
    return {"past_steps": [(plan[0], response["messages"][-1].content)]}

async def replan_node(state: PlanExecute) -> dict:
    output = await replanner.ainvoke(state)
    if isinstance(output.action, Response):
        return {"response": output.action.response}
    return {"plan": output.action.steps}
```

- **Adapt:** comments are partly in Italian; translate. Use it to point out two weaknesses: steps
  are free text, and nothing distils what has been learned.
- **Since ADR-0010:** v1 keeps the tutorial's state, planner prompt and executor task, but its
  replanner (the planner's prompt plus the steps done, rewriting the remaining plan, `Union`) is
  replaced by a checker with its own prompt and a cursor advanced in Python. The tutorial is
  named in one sentence of the notebook (langgraph commit `23961cf`,
  `docs/docs/tutorials/plan-and-execute/plan-and-execute.ipynb`).

### [S4.2] v2: structured steps, a curated knowledge field, full-replan feedback

- **Where:** `nlq` `notebooks/alessandro/04_test_planner.ipynb` (`PlanStep`, `Act`,
  `PLANNER_SYSTEM_PROMPT`, `REPLANNER_PROMPT_TEMPLATE`, `plan_node`, `agent_node`, `replan_node`,
  `should_end`); an earlier iteration in `notebooks/alessandro2/01_test_planner.ipynb`
- **Shows:**

```python
class PlanStep(BaseModel):
    action: str = Field(description="Short label for the step (e.g. 'get_person_details').")
    description: str = Field(description="Exactly what to do and which tool to call with which inputs.")
    reason: str = Field(description="Why this step is needed and what it contributes to answering the objective.")

# Flat schema avoids oneOf, which Azure OpenAI structured output does not support
class Act(BaseModel):
    knowledge: str                         # always rewritten: curated summary of everything known
    response: str | None = None            # 1. answer
    steps: list[PlanStep] | None = None    # 2. continue with the remaining steps
    replan_feedback: str | None = None     # 3. plan is wrong: go back to the planner

def should_end(state: PlanExecute) -> Literal["agent_node", "plan_node", "__end__"]:
    if state.get("response"):
        return END
    if state.get("replan_feedback"):
        return "plan_node"
    return "agent_node"
```

  Plus prompts written for full autonomy ("NEVER ask the user for clarification… pick the single
  best match… state clearly which one you chose and why") and a search-fallback ladder (exact
  phrase → AND of prefix wildcards → single term with post-filtering), stated in both the planner
  and the agent prompts. The test cells document real failure cases (swapped first and last
  names, lower case, partial surnames).
- **Adapt:** the main v2 demo. Swap the `spine` dataset for the course data; keep the
  `astream` + `_print_node` pretty-printer, which works well live.

### [S4.3] v3: the split-call variant (teaching size)

- **Where:** `grb` `agent/sharadar_analyst/` (`sharadar_analyst_graphs.py`,
  `sharadar_analyst_nodes.py`: `validate_plan`, `plan_node`, `_waves`, `execute_node`,
  `answer_node`, `reflect_node`; `sharadar_analyst_schemas.py`: `QuestionPlan`, `QuestionMode`,
  `AnalystBudget`, `DecisionRecord`); decision `grb` `docs/adr/0004-sharadar-analyst-agent.md`
- **Shows:** the complete v3 in about 1,000 lines over eight files, synchronous, one graph per
  question.

```python
def validate_plan(raw, question, company_hint, budget) -> tuple[QuestionPlan | None, list[str]]:
    """Python owns plan validity. Returns the corrected plan (None when no company
    can be identified) and a note for every correction."""
    # renames duplicate ids, truncates to max_sub_questions, drops dangling depends_on,
    # drops all dependencies on a cycle, falls back to one sub-question = the whole question

def _waves(subs: list[SubQuestion]) -> list[list[SubQuestion]]:
    """Independent sub-questions first; a dependent one runs after its dependencies."""

# execute_node: for each wave, run_sub_question (the ReAct loop of [S2.2]) in a ThreadPoolExecutor;
# each sub-question sees its dependencies' evidence, its own prior evidence, and reviewer feedback.

# reflect_node, retry_retrieval: "re-run the sub-questions that found nothing; if every one
# found something, the gap is in what was found, so re-run all of them."
```

```python
class AnalystBudget(BaseModel):
    """Enforced in Python, never by the model."""
    max_sub_questions: int = 8
    max_tool_rounds_per_sub_question: int = 4
    max_calls_per_round: int = 6
    max_retrieval_retries: int = 1
    max_answer_retries: int = 1
    max_llm_calls: int = 30
    max_parallel: int = 4
```

- **Adapt:** the reference implementation for segment 4. Replace the Sharadar tools (paid data
  feed) with the course's SEC EDGAR company-facts tools (ADR-0001).
- **Since ADR-0010:** only the idea of `validate_plan` is used (v3 validates a list of
  sub-question strings and the planner's scope fields). The loop per sub-question, waves and the
  budget are not built; the reserve is told in the notebook's §4.5.

### [S4.4] v3, hardened: knowledge extraction with verification, budget reserve

- **Where:** `mir` `src/mir/agents/interrogation/graph.py` (`build_interrogation_graph`, `_merge`,
  `InterrogationAgent`), `nodes.py` (`LlmCallCounter`, `validate_plan`, `execute_plan`),
  `synthesis.py` (`extract_knowledge`, `synthesise`); prompts in `prompts/interrogation/`
  (`planner.md`, `executor.md`, `knowledge.md`, `answerer.md`, `reflector.md`); decision record
  `docs/adr/0052-interrogation-agent-plan-execute-subgraph.md` (Context, Why not, three sets of
  amendments)
- **Shows:**
  - an extra **extract** node between retrieval and answer: per sub-question, atomic facts whose
    numbers must appear verbatim in the cited passage, or the fact is dropped; the answerer sees
    verified facts only, never raw passages;
  - **handles, not ids:** the model cites `e3` (evidence) and `s1.f2` (a fact); Python maps them,
    so "a hallucinated citation is structurally impossible";
  - a **budget reserve** shared across parallel async loops:

```python
class LlmCallCounter:
    """Per-question LLM-call budget, shared across parallel loops. asyncio is
    single-threaded, so check-and-increment needs no lock."""
    def spend(self, reserve: int = 0) -> bool:
        """`reserve` calls stay untouchable by this caller: the executor loops pass the
        downstream stages' needs (extraction, answer, reflection) so a wide fan-out cannot
        starve them."""
        if self.used >= self.limit - reserve:
            return False
        self.used += 1
        return True
```

  - one compiled graph per question, because the call counter is per question;
  - a recorded `DecisionRecord` per node (plan chosen and corrections, calls made, verdict, why).
- **ADR-0052 is the best "why" document in the four projects:** it explains why an agent loop
  already in place was not enough (longitudinal questions, unreliable section labels,
  all-or-nothing answers), what was rejected (porting the reference graph as is, rewriting in
  place, fixing the data first), and the first measured effect. Use it as the narrative for v3.
- **Adapt:** concepts and excerpts only; the code depends on the gateway, ledger and stamping
  layers. Strip `as_of`, blinding and the P1 vocabulary; keep "numbers must come from evidence" as
  a plain guardrail.
- **Since ADR-0010:** prose only (§4.5): verified extraction and the reserve.

### [S4.5] At scale: a sub-question subgraph, Python-resolved plans, refinement

- **Where:** `grb` `agent/advanced_question_answering/advanced_question_answering_graphs.py`
  (`create_sub_question_workflow`, `create_advanced_question_answering_workflow`), `planner_nodes.py`,
  `plan_resolution.py`, `sub_question_nodes.py`, `synthesis_nodes.py`; overview
  `docs/architecture/advanced-question-answering.md`; decision `docs/adr/0005-advanced-question-answering.md`
- **Shows:** the sub-question graph is compiled once and invoked from a node of the parent graph
  (`run_sub_question_node(..., sub_app=sub_app)`); the planner decides *kinds* of sub-question
  (`panel` / `narrative` / `derived`) and *kinds* of period, while Python resolves every fact
  (company → CIK, fiscal years from the filing index, one narrative per year, dependencies,
  budget); `next_sub_question` refines a template ("the MD&A of the worst year") into concrete
  sub-questions once the answers it depends on exist; the final reflection can `retry_synthesis`
  or `rerun` one sub-question.

```
log_question -> load_planning_guidance -> planner -> resolve_plan -> load_guidance -> next_sub_question
next_sub_question -> (run_sub_question -> next_sub_question | done)
done -> synthesise -> final_reflection -> (retry_synthesis | rerun -> next_sub_question | end)
```

- **Adapt:** overview slide and the diagram only. Show the subgraph wiring as code (10 lines).
- **Since ADR-0010:** v3 takes this module's main idea, a whole agent per sub-question (Module 3's,
  compiled once, fanned out with `Send`); plans resolved in Python and template refinement are
  prose in §4.5. The joiner that answers or replans follows LLMCompiler (langgraph commit
  `23961cf`, `docs/docs/tutorials/llm-compiler/LLMCompiler.ipynb`: `JoinOutputs`).

---

## Segment 5 — Agentic memory

### [S5.1] Working memory: state, reducers, knowledge, ledger

- **Where:** reducer in `nlq` `04_test_planner.ipynb` (`past_steps: Annotated[list[tuple],
  operator.add]`); growing knowledge in `bgr` `agent/state.py`; evidence ledger in `grb`
  `agent/sharadar_analyst/sharadar_analyst_evidence.py` (`EvidenceLedger`) and
  `agent/advanced_question_answering/evidence.py` (`RunLedger`)
- **Shows:** three grains of working memory: an append-only log (reducer), a rewritten summary
  (growing knowledge or curated `knowledge`), and an addressable store of evidence with short
  handles (`[e12]`) that answers must cite.
- **Adapt:** one slide comparing them; the ledger is a small class worth writing live.
- **As built (2026-12-18):** no new example. Module 2's extended agent is streamed on q4
  (`stream_mode=["updates", "values"]`), one row per node: the keys it wrote, the attempt log and
  evidence growing (reducers), the knowledge rewritten; `analyse` called by hand. The ledger is
  dropped (ADR-0009, decision 11).

### [S5.2] Thread memory and human-in-the-loop: checkpointer + `interrupt()`

- **Where:** `mir` `src/mir/agents/graphs/intake.py` (module docstring; `elicit` and `await_user`
  nodes; `compile_intake_graph(checkpointer=...)`); the Postgres saver is built in
  `src/mir/store/postgres/checkpointer.py` (`AsyncPostgresSaver`); turns also written to
  conversation memory via `MemoryPort.add_conversation_message`
- **Shows:** `START -> elicit -> [ready or turn cap?] -> finalize -> END`, else
  `-> await_user -> elicit`. The key lesson from the docstring:

> When a node calls `interrupt()`, the graph persists a checkpoint and pauses; on resume the *same
> node function reruns from its own top*… Putting the LLM call and the `interrupt()` call in one
> node would silently re-run (and re-bill) the LLM every time the user replies, and the
> assistant_message the model regenerates on that rerun might not even match the one the user
> actually saw. Splitting `elicit` (LLM call, no interrupt) from `await_user` (interrupt call, no
> LLM call…) means each node's "before-the-interrupt" work is either absent or a no-op read.

- **Adapt:** rebuild with `InMemorySaver` and a `thread_id`; resume with `Command(resume=...)`.
  Show the one-node version first and count the duplicate LLM calls.
- **Superseded (2026-12-18, ADR-0009 amended):** the clarification turn is gone from Module 5.
  The thread is taught as a conversation of several turns instead: `m5_memory/conversation.py`
  (`rewrite` → `research`, the agent run fresh per turn, the thread keeps `messages`); new code,
  no source. `interrupt()` is one sentence in the notebook; the MIR lesson above is not shown.

### [S5.3] Episodic memory: the ContextGraph trace in Neo4j

- **Where:** `grb` `services/context_graph.py` (`log_question`, `log_retrieval_step`,
  `log_tool_call`, `log_documents_retrieved`, `log_relevant_documents`, `log_answer`,
  `load_question_retrieval_data`); calls from every node in
  `agent/advanced_question_answering/retrieval_nodes.py`; schema
  for the advanced engine in `docs/architecture/advanced-question-answering.md` ("What the
  ContextGraph records")
- **Shows:** a run as a graph: `Question -[:HAS_RETRIEVAL_PHASE]-> ... -[:HAS_RETRIEVAL_ITERATION]->
  ... -[:HAS_TOOL_CALL]-> ... -[:RETRIEVED_DOCUMENT]-> Chunk`, answering phases, `NEXT_STEP`
  chains, `HAS_USER_FEEDBACK`, `HAS_CURATION`. Logging is wrapped in `try/except` so a trace
  failure never breaks a run. This trace is what the curator reads back ([S5.5]).
- **Adapt:** a reduced schema (Question, Step, ToolCall, Chunk, Answer) and five Cypher queries
  learners run: "which tool calls returned nothing?", "which chunks were retrieved but never
  cited?", and so on.

### [S5.4] Episodic memory through a memory library: `MemoryPort`

- **Where:** `mir` `src/mir/memory/port.py`
- **Shows:** a thin port over `neo4j-agent-memory` (Neo4j Labs, v0.5): the only module allowed to
  import it (enforced with import-linter); buffered fire-and-forget writes of
  `ReasoningTrace -[:HAS_STEP]-> ReasoningStep {agent_role, thought, prompt_sha256, provider,
  model, evidence_ids, latency_ms, tokens}`; a `:TOUCHED` edge to an entity for one-hop audit
  queries; `flush()` at graph boundaries. Configuration rules: `llm=None`, extraction off,
  enrichment and geocoding off ("A call the library makes is a call [you] did not log"), and
  refuse to start if `MEMORY_API_KEY` is set (it silently reroutes memory to a hosted service).
  The docstring records three places where the library's documented snippet did not match its
  real API.
- **Adapt:** a "build vs adopt" slide: hand-rolled ContextGraph ([S5.3]) vs library + port. The
  port pattern itself is the lesson.

### [S5.5] Procedural memory: playbooks that learn from runs

- **Where:** `grb` `agent/playbook_curator/` (classic: `playbook_curator_graphs.py`,
  `playbook_curator_nodes.py`, `playbook_curator_schemas.py`; guidance retrieval:
  `retriever/playbook_guidance_retriever_graphs.py`, `retriever/playbook_guidance_retriever_nodes.py`);
  storage `services/playbook.py`; advanced engine `agent/playbook_curator/advanced/` (ADR-0007),
  batch comparative curator `agent/playbook_curator/advanced/comparative/` (ADR-0009); wiring into
  a run in `agent/question_answering.py` (`answer(..., use_guidance=True)`). The original version
  is in `mir` `references/agenticrag-benchmark/agent/playbook_curator/`.
- **Shows:** two graphs.
  - **Curate (after a run):** `load_question_data → retrieval_reflector → retrieval_curator →
    answering_reflector → answering_curator → mark_question_processed`. The reflector returns a
    diagnosis with an error category (`wrong_document`, `wrong_tool`, `poor_query`,
    `repeated_failed_query`, `missing_filter`, …) and tags each guidance bullet it was given as
    `helpful | harmful | neutral`; the curator emits operations:

```python
class CuratorOperation(BaseModel):
    action: Literal["ADD", "UPDATE", "DELETE", "SKIP"]
    section: Literal["strategies_and_rules", "tool_usage_templates", "pitfalls_and_failures",
                     "domain_knowledge", "answer_strategies", "user_preferences", ...]
    target_id: Optional[str]
    content: str
```

  - **Retrieve (before a run):** classify the question into a category (existing or new) → load
    that category's retrieval and answering playbooks → one LLM call per playbook extracts up to
    five guidance items, each with `source_content_ids`; the prompt forbids inventing guidance
    that is not in the playbook. The run links the question to the entries used
    (`RELEVANT_FOR_BUILDING_GUIDANCE`), so the next curation can tag them.
  - **Rules added after real use (ADR-0007):** entries must be generic (Python drops an ADD or
    UPDATE that names a company, ticker or four-digit year); a 30-entry cap with consolidation
    instead of overflow; answering playbooks keyed by question category; one shared definitions
    playbook (measure definitions and sign conventions); the user's 0–5 rating overrides the
    engine's own success signal.
- **Adapt:** build the classic two graphs on LangGraph's `Store` first (namespaces = playbook ids),
  then show the Neo4j version. The generator → reflector → curator split with helpful/harmful
  counters resembles the ACE approach ("Agentic Context Engineering", 2025); check the reference
  before citing it on a slide.

### [S5.6] Did the memory help? The honest evaluation

- **Where:** `grb` `docs/evaluations/phase5-playbooks.md`; `grb` `README.md` ("Advanced engine:
  playbook evaluation"); scripts `scripts/run_advanced_validation.py`, `scripts/blind_rating.py`
- **Shows:** method: learning companies vs held-out companies, guidance off vs on, three runs per
  mode, blind A/B rating on four criteria. Result: "guidance does not help: on a clean
  ContextGraph, 3.83 with guidance against 4.10 without, three runs per mode, at 24% more LLM
  calls", even though it consistently cut retrieval iterations (48 → 38, 24 → 18, 33 → 23) and
  improved structure in individual rounds.
- **Adapt:** the closing slide of segment 5. Do not cut it: an honest negative result is rare
  material in a course and shows how to evaluate a pattern.

---

## Optional extensions

### [X.1] Multi-agent debate with a Python-anchored verdict

- **Where:** `mir` `src/mir/agents/deliberation.py`; prompts `prompts/deliberation/bull.md`,
  `bear.md`, `arbiter.md`
- **Shows:** Bull and Bear see only a shared card and the public transcript, for capped rounds; the
  Arbiter writes no numbers: it names a `metric` and a `threshold_anchor`
  (`current | worst_year | cagr | zero`) and Python computes and renders the falsifier.

### [X.2] Guardrails between the LLM and the user

- **Where:** `mir` `src/mir/agents/guards/numeric_guard.py`, `citation_checker.py`; `grb`
  `agent/advanced_question_answering/evidence.py` (`run_guard`, `cite_line_arithmetic`, `calc`)
- **Shows:** arithmetic only through a `calc` tool over evidence handles; figures checked against
  cited evidence with tolerance for scale and rounding; known measure errors refused (for example
  a free cash flow that does not subtract capex).

### [X.3] Versioned prompts and stamped calls

- **Where:** `grb` `agent/advanced_question_answering/prompt_library.py`, `prompts/*.md`,
  `docs/adr/0006-versioned-prompts.md`, `tests/test_advanced_prompts.py`; `mir` `src/mir/llm`
  (`load_prompt`, `call_with_stamp`), `prompts/`
- **Shows:** prompts as Markdown files with `{{name}}` placeholders; version = first 12 hex
  characters of the SHA-256; every call stamped with provider, model and prompt version; a test
  that fails on any unversioned message.

### [X.4] Measuring a pattern change

- **Where:** `mir` `docs/adr/0052-interrogation-agent-plan-execute-subgraph.md` (Session 33,
  "Measured effect"); `grb` `docs/evaluations/phase5-playbooks.md`
- **Shows:** answered-or-partial 2/12 → 8/12 after the plan-and-execute redesign, with the caveat
  written into the record: "Not a comparison with the old Interrogator, and not a correctness
  measure."

---

## What to strip from every example

- Domain invariants of `mir` (bitemporal `known_at`/`as_of`, blinding and redaction, the gateway,
  Decimal money paths, P1–P7 labels). Keep the transferable idea: *numbers come from tools, not
  from the model*.
- EDGAR rate limiting, retry and cache layers *from the lesson code* (they live once, in
  `agentic_patterns.edgar`, ported in Module 0); Sharadar downloads (paid feed, not used).
- Docling/PDF ingestion details (covered in "Beyond GraphRAG").
- Prompt length: production prompts run to 60–100 lines. Show the structure, link the full text
  in the repository.
