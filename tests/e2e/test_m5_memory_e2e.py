"""Live checks for Module 5's `MemoryPort` against the course Neo4j (no model calls: extraction
off). Skipped when Neo4j is not reachable or the course graph is not loaded.

Run with:
    .venv/bin/pytest -m e2e tests/e2e/test_m5_memory_e2e.py

Each test writes under its own session id and deletes only what it wrote.
"""

import uuid

import pytest

from agentic_patterns.clients import run_query
from agentic_patterns.common.retrieval import ReportedFact, RetrievedChunk
from agentic_patterns.m5_memory.trace import RunOutcome, StepRecord, ToolCallRecord


def _course_graph_loaded() -> bool:
    try:
        return bool(run_query("MATCH (c:Company {ticker: 'WMT'}) RETURN c LIMIT 1"))
    except Exception:  # noqa: BLE001 - any connection failure means: skip
        return False


pytestmark = [
    pytest.mark.e2e,
    pytest.mark.skipif(not _course_graph_loaded(), reason="Neo4j or the course graph not available"),
]


@pytest.fixture
def port():
    from agentic_patterns.m5_memory.port import MemoryPort

    with MemoryPort(extract=False) as memory:
        yield memory


@pytest.fixture
def session():
    session_id = f"e2e-{uuid.uuid4().hex[:8]}"
    yield session_id
    run_query(
        """
        MATCH (t:ReasoningTrace {session_id: $s})
        OPTIONAL MATCH (t)-[:HAS_STEP]->(st)
        OPTIONAL MATCH (st)-[:USES_TOOL]->(tc)
        DETACH DELETE t, st, tc
        """,
        {"s": session_id},
    )
    run_query(
        """
        MATCH (c:Conversation {session_id: $s})
        OPTIONAL MATCH (c)-[:HAS_MESSAGE]->(m)
        DETACH DELETE c, m
        """,
        {"s": session_id},
    )


def _evidence():
    row = run_query(
        "MATCH (c:Chunk {ticker: 'WMT'}) RETURN c.id AS id, c.fiscal_year AS fy, c.item AS item, "
        "c.sequence AS seq LIMIT 1"
    )[0]
    chunk = RetrievedChunk(row["id"], "text", "WMT", row["fy"], row["item"], "s", 1.0, row["seq"])
    fact_row = run_query(
        "MATCH (f:Fact {ticker: 'WMT', concept: 'NetIncomeLoss'}) RETURN f.fiscal_year AS fy LIMIT 1"
    )[0]
    fact = ReportedFact("WMT", "NetIncomeLoss", "Net income", fact_row["fy"], 1.0, "USD", "")
    return chunk, fact


def test_a_trace_links_steps_to_tool_calls_evidence_and_companies(port, session):
    chunk, fact = _evidence()
    trace_id = port.start_trace(session_id=session, task="e2e question")
    call = ToolCallRecord(tool="semantic_search", args={"query": "x"}, status="success",
                          outcome="2 new result(s)", evidence=(chunk, fact))
    port.add_step(trace_id, StepRecord(node="execute", action="execute 1 call(s)",
                                       tool_calls=(call,), tickers=("WMT",), duration_ms=5))
    port.add_step(trace_id, StepRecord(node="answer", action="answer -> answered",
                                       observation="a", cited=(fact,)))
    port.complete_trace(trace_id, RunOutcome(success=False, summary="s", error_kind="partial",
                                             metrics={"rounds": 1.0}))

    rows = run_query(
        """
        MATCH (t:ReasoningTrace {id: $id})-[:HAS_STEP]->(s:ReasoningStep)
        RETURN s.node AS node, s.duration_ms AS ms,
               COUNT { (s)-[:USES_TOOL]->()-[:RETRIEVED]->() } AS retrieved,
               COUNT { (s)-[:CITED]->(:Fact) } AS cited,
               COUNT { (s)-[:TOUCHED]->(:Company {ticker: 'WMT'}) } AS touched,
               t.error_kind AS status, t.success AS success
        ORDER BY s.step_number
        """,
        {"id": trace_id},
    )
    assert [r["node"] for r in rows] == ["execute", "answer"]
    assert (rows[0]["ms"], rows[0]["retrieved"], rows[0]["touched"]) == (5, 2, 1)
    assert rows[1]["cited"] == 1
    assert (rows[0]["status"], rows[0]["success"]) == ("partial", False)


def test_a_message_mentions_the_analysed_companies_and_starts_a_trace(port, session):
    trace_id = port.start_trace(session_id=session, task="q")
    message_id = port.add_message(session_id=session, role="user", content="Walmart?",
                                  mentions=["WMT"])
    port.link_trace_to_message(trace_id, message_id)
    rows = run_query(
        """
        MATCH (t:ReasoningTrace {id: $t})-[:INITIATED_BY]->(m:Message)-[r:MENTIONS]->(c:Company)
        RETURN c.ticker AS ticker, r.source AS source
        """,
        {"t": trace_id},
    )
    assert rows == [{"ticker": "WMT", "source": "analysis"}]

