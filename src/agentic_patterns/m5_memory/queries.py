"""Audit queries over the decision trace and the conversation memory (ADR-0009).

The trace and the course graph are one graph, so each question below is a short path:

    (:Message)<-[:INITIATED_BY]-(:ReasoningTrace)-[:HAS_STEP]->(:ReasoningStep)
        -[:USES_TOOL]->(:ToolCall)-[:RETRIEVED]->(:Chunk|:Fact)
    (:ReasoningStep)-[:CITED]->(:Chunk|:Fact)
    (:ReasoningStep)-[:TOUCHED]->(:Company)
    (:Message)-[:MENTIONS]->(:Entity)            (adopted :Company nodes are entities too)

Run them with `clients.run_query`; each takes the parameters it names (`$trace_id`,
`$session_id`, `$ticker`).
"""

# The traces, newest first, with how each ended.
TRACES = """
MATCH (t:ReasoningTrace)
RETURN t.id AS trace_id, t.task AS question, t.success AS success,
       coalesce(t.error_kind, '') AS status, COUNT { (t)-[:HAS_STEP]->() } AS steps
ORDER BY t.started_at DESC
"""

# One trace, step by step: what each node thought, did and saw.
TRACE_STEPS = """
MATCH (:ReasoningTrace {id: $trace_id})-[:HAS_STEP]->(s:ReasoningStep)
RETURN s.step_number AS step, s.node AS node, s.duration_ms AS ms, s.action AS action,
       coalesce(s.thought, '') AS thought, coalesce(s.observation, '') AS observation
ORDER BY step
"""

# Tool calls that ran and brought back nothing new.
EMPTY_TOOL_CALLS = """
MATCH (t:ReasoningTrace)-[:HAS_STEP]->(:ReasoningStep)-[:USES_TOOL]->(tc:ToolCall)
WHERE tc.status = 'success' AND NOT (tc)-[:RETRIEVED]->()
RETURN t.task AS question, tc.tool_name AS tool, tc.arguments AS arguments,
       tc.result AS outcome
"""

# Evidence a run retrieved and its answer never cited.
RETRIEVED_NOT_CITED = """
MATCH (t:ReasoningTrace)-[:HAS_STEP]->(:ReasoningStep)-[:USES_TOOL]->(:ToolCall)
      -[:RETRIEVED]->(e)
WITH t, collect(DISTINCT e) AS retrieved
OPTIONAL MATCH (t)-[:HAS_STEP]->(:ReasoningStep)-[:CITED]->(c)
WITH t, retrieved, collect(DISTINCT c) AS cited
RETURN t.task AS question, size(retrieved) AS retrieved, size(cited) AS cited,
       size([e IN retrieved WHERE NOT e IN cited]) AS never_cited
ORDER BY never_cited DESC
"""

# Why runs stopped: the status, and the last grading or planning decision before the answer.
WHY_STOPPED = """
MATCH (t:ReasoningTrace)-[:HAS_STEP]->(s:ReasoningStep)
WHERE s.node IN ['evaluate', 'strategy', 'analyse']
WITH t, s ORDER BY s.step_number DESC
WITH t, collect(s)[0] AS last
RETURN t.task AS question, coalesce(t.error_kind, 'answered') AS status,
       last.node AS last_decision, last.action AS action
"""

# Every run that touched a company, one hop from the company.
TRACES_FOR_COMPANY = """
MATCH (c:Company {ticker: $ticker})<-[:TOUCHED]-(s:ReasoningStep)<-[:HAS_STEP]-(t:ReasoningTrace)
RETURN t.task AS question, coalesce(t.error_kind, 'answered') AS status,
       collect(DISTINCT s.node) AS nodes
"""

# From an answer's citations to the filings they come from.
CITED_SOURCES = """
MATCH (:ReasoningTrace {id: $trace_id})-[:HAS_STEP]->(:ReasoningStep)-[:CITED]->(e)
OPTIONAL MATCH (f:Filing)-[:HAS_SECTION]->(:Section)-[:HAS_CHUNK]->(e)
OPTIONAL MATCH (e)-[:REPORTED_IN]->(rf:Filing)
WITH e, coalesce(f, rf) AS filing
RETURN labels(e)[0] AS kind, coalesce(e.ticker, '') AS ticker, e.fiscal_year AS fiscal_year,
       coalesce(e.concept, e.item) AS concept_or_item, filing.form AS form,
       filing.filing_date AS filed
"""

# The library's own running statistics on each tool.
TOOL_STATS = """
MATCH (t:Tool)
RETURN t.name AS tool, t.total_calls AS calls, t.successful_calls AS succeeded,
       t.failed_calls AS failed
ORDER BY calls DESC
"""

# What a conversation mentioned: extracted entities, and companies linked by the analysis.
CONVERSATION_ENTITIES = """
MATCH (:Conversation {session_id: $session_id})-[:HAS_MESSAGE]->(m:Message)-[r:MENTIONS]->(e:Entity)
RETURN e.name AS entity, e.type AS type, e:Company AS course_company,
       coalesce(r.source, 'extractor') AS source, count(m) AS messages
ORDER BY messages DESC, entity
"""

# Relations the extractor wrote between entities, with its confidence and the evidence sentence.
EXTRACTED_RELATIONS = """
MATCH (a:Entity)-[r:RELATED_TO]->(b:Entity)
RETURN a.name AS subject, r.relation_type AS relation, b.name AS object,
       r.confidence AS confidence, r.evidence[0] AS evidence
ORDER BY confidence DESC
"""

# Entities the library suspects are duplicates, and how sure it is.
SAME_AS_CANDIDATES = """
MATCH (a:Entity)-[r:SAME_AS]->(b:Entity)
RETURN a.name AS entity, b.name AS same_as, r.match_type AS match, r.confidence AS confidence,
       r.status AS status
"""

# For Neo4j Browser (graph view): one trace, its steps, tool calls, evidence and companies.
TRACE_GRAPH = """
MATCH p = (t:ReasoningTrace {id: $trace_id})-[:HAS_STEP]->(s:ReasoningStep)
OPTIONAL MATCH q = (t)-[:INITIATED_BY]->(:Message)
OPTIONAL MATCH r = (s)-[:USES_TOOL]->(:ToolCall)-[:RETRIEVED]->()
OPTIONAL MATCH c = (s)-[:CITED|TOUCHED]->()
RETURN p, q, r, c
"""

# For Neo4j Browser (graph view): a conversation, its messages, what they mention, and the
# traces they started.
CONVERSATION_GRAPH = """
MATCH p = (:Conversation {session_id: $session_id})-[:HAS_MESSAGE]->(m:Message)
OPTIONAL MATCH q = (m)-[:MENTIONS]->(:Entity)
OPTIONAL MATCH r = (m)<-[:INITIATED_BY]-(:ReasoningTrace)
RETURN p, q, r
"""
