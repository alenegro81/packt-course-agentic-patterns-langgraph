"""`MemoryPort`: the course's only door to Neo4j Agent Memory (`neo4j-agent-memory`, Neo4j Labs).

Every call into the library goes through this class, so an upstream change (a Labs project, no
API stability guarantee) is a one-file fix, and the rest of the course speaks in its own records
(`trace.StepRecord`, `trace.RunOutcome`). What the port adds to the library (ADR-0009):

- **Sync over async.** The library is async; the course is not. The port runs one event loop on a
  background thread and waits for each call, which also works inside Jupyter's running loop.
- **Our model and embeddings** (`providers`): the library's extraction calls go through
  `get_llm()` and can be counted; nothing is sent to a provider the settings did not choose.
- **The backend is set, never inferred.** Left unset, the library switches to its hosted service
  when `MEMORY_API_KEY` is in the environment; `backend="bolt"` keeps memory in the course's
  Neo4j.
- **Edges the library does not write:** `(:ToolCall)-[:RETRIEVED]->(:Chunk|:Fact)`,
  `(:ReasoningStep)-[:CITED]->(:Chunk|:Fact)`, `(:ReasoningStep)-[:TOUCHED]->(:Company)` keyed
  by ticker, and `(:Message)-[:MENTIONS {source: 'analysis'}]->(:Company)` for the companies the
  analysis resolved. The library's own `touched_entities` and `explicit_mentions` match entities
  by name and type, and a message gets either extraction or explicit mentions, not both.
- **A trace never breaks a run.** Trace writes log a warning and return `None` on failure.

`adopt_companies()` adds `:Entity` and the library's `id` / `type` / `name_key` / `surface_keys`
to the course's `:Company` nodes, so extracted mentions land on them; `unadopt_companies()` and
`clear()` undo it. The `poleo` ontology is used, not `business`: `business` labels every
extracted company `:Company`, which would mix subsidiaries and competitors into the course's own
companies.
"""

import asyncio
import logging
import threading
from collections.abc import Coroutine, Sequence
from typing import TYPE_CHECKING, Any, Self, TypeVar

from langchain_core.callbacks import BaseCallbackHandler
from neo4j_agent_memory import MemoryClient, MemorySettings, Neo4jConfig
from neo4j_agent_memory.config.settings import (
    EnrichmentConfig,
    ExtractionConfig,
    ExtractorType,
    GeocodingConfig,
    SchemaConfig,
)
from neo4j_agent_memory.core.memory import ToolCallStatus
from neo4j_agent_memory.schema.models import TraceOutcome

from agentic_patterns.clients import get_llm
from agentic_patterns.config import settings
from agentic_patterns.m5_memory.providers import FastEmbedProvider, LangChainProvider
from agentic_patterns.m5_memory.trace import evidence_keys

if TYPE_CHECKING:
    from agentic_patterns.common.tools import Evidence
    from agentic_patterns.m5_memory.trace import RunOutcome, StepRecord

log = logging.getLogger(__name__)
T = TypeVar("T")

# Every label the library writes; `clear()` deletes these nodes (adopted companies excepted).
MEMORY_LABELS = (
    "Conversation", "Message", "Entity", "Preference", "ReasoningTrace", "ReasoningStep",
    "Tool", "ToolCall", "User", "ConsolidationRun", "MemoryReadAudit",
)
LIBRARY_COMPANY_KEYS = ("id", "type", "name_key", "surface_keys", "canonical_name", "embedding")

_STEP_PROPERTIES = """
MATCH (s:ReasoningStep {id: $step_id})
SET s.node = $node, s.duration_ms = $duration_ms
WITH s
UNWIND $tickers AS ticker
MATCH (c:Company {ticker: ticker})
MERGE (s)-[:TOUCHED]->(c)
"""

_LINK_CHUNKS = """
MATCH (n) WHERE n.id = $node_id AND (n:ToolCall OR n:ReasoningStep)
UNWIND $chunk_ids AS chunk_id
MATCH (c:Chunk {id: chunk_id})
MERGE (n)-[:%(rel)s]->(c)
"""

_LINK_FACTS = """
MATCH (n) WHERE n.id = $node_id AND (n:ToolCall OR n:ReasoningStep)
UNWIND $facts AS f
MATCH (x:Fact {ticker: f.ticker, concept: f.concept, fiscal_year: f.fiscal_year})
MERGE (n)-[:%(rel)s]->(x)
"""

_MENTIONS = """
MATCH (m:Message {id: $message_id})
UNWIND $tickers AS ticker
MATCH (c:Company {ticker: ticker})
MERGE (m)-[r:MENTIONS]->(c)
  ON CREATE SET r.source = 'analysis'
"""

_UNADOPT = f"""
MATCH (c:Company:Entity)
REMOVE c:Entity, c:Organization, {", ".join(f"c.{k}" for k in LIBRARY_COMPANY_KEYS)}
RETURN count(c) AS unadopted
"""

_CLEAR = """
MATCH (n) WHERE any(label IN labels(n) WHERE label IN $labels) AND NOT n:Company
DETACH DELETE n
RETURN count(n) AS deleted
"""


def memory_settings(
    llm_provider: LangChainProvider, embedder: FastEmbedProvider, *, extract: bool
) -> MemorySettings:
    """The library's settings, all explicit: the course's Neo4j, our providers, LLM extraction
    with the `poleo` ontology (or none), no enrichment or geocoding (calls to Wikipedia, Diffbot
    and geocoders), and never the `.env` the library would read on its own."""
    return MemorySettings(
        _env_file=None,
        backend="bolt",
        neo4j=Neo4jConfig(
            uri=settings.neo4j_uri, username=settings.neo4j_username,
            password=settings.neo4j_password, database=settings.neo4j_database,
        ),
        embedding=embedder,
        llm=llm_provider,
        extraction=ExtractionConfig(
            extractor_type=ExtractorType.LLM if extract else ExtractorType.NONE
        ),
        schema_config=SchemaConfig(ontology_template="poleo"),
        enrichment=EnrichmentConfig(enabled=False),
        geocoding=GeocodingConfig(enabled=False),
    )


class MemoryPort:
    """Sync access to the library's conversation, entity and reasoning memory. Use as a context
    manager, or call `close()`.

    `callbacks` (e.g. a `CallMeter`) see every model call the library makes."""

    def __init__(
        self, *, callbacks: Sequence[BaseCallbackHandler] = (), extract: bool = True
    ) -> None:
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True,
                                        name="agent-memory")
        self._thread.start()
        self.llm_provider = LangChainProvider(get_llm(), callbacks)
        self.extract = extract
        self.client = MemoryClient(
            memory_settings(self.llm_provider, FastEmbedProvider(), extract=extract)
        )
        self._run(self.client.connect())
        rows = self._cypher("MATCH (c:Company) RETURN c.ticker AS ticker, c.name AS name")
        self.company_names = {r["ticker"]: r["name"] for r in rows}

    # plumbing

    def _run(self, coro: Coroutine[Any, Any, T], timeout: float = 300) -> T:
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout)

    def _cypher(self, query: str, params: dict[str, Any] | None = None) -> list[dict]:
        return self._run(self.client.graph.execute_write(query, params or {}))

    def _safe(self, what: str, coro: Coroutine[Any, Any, T]) -> T | None:
        """Run a trace write; on failure log it and return None: the run goes on untraced."""
        try:
            return self._run(coro)
        except Exception as exc:  # noqa: BLE001 - any failure of a trace write is logged, not raised
            log.warning("agent memory: %s failed: %s", what, exc)
            return None

    def close(self) -> None:
        try:
            self._run(self.client.close(), timeout=30)
        finally:
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(timeout=5)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # setup (reversible)

    def adopt_companies(self) -> int:
        """Make the course's `:Company` nodes library entities (`ORGANIZATION`). Idempotent."""
        report = self._run(self.client.schema.adopt_existing_graph({"Company": "ORGANIZATION"}))
        return sum(r.migrated_count for r in report.by_label)

    def unadopt_companies(self) -> int:
        """Remove what `adopt_companies` added to the `:Company` nodes."""
        return self._cypher(_UNADOPT)[0]["unadopted"]

    def clear(self) -> int:
        """Delete every node the library wrote (traces, messages, extracted entities), keeping
        the course graph; adopted companies stay adopted."""
        return self._cypher(_CLEAR, {"labels": list(MEMORY_LABELS)})[0]["deleted"]

    # trace

    def start_trace(self, *, session_id: str, task: str) -> str | None:
        async def write() -> str:
            trace = await self.client.reasoning.start_trace(session_id, task)
            return str(trace.id)

        return self._safe("start_trace", write())

    def add_step(self, trace_id: str | None, step: "StepRecord") -> str | None:
        """One `ReasoningStep` with its tool calls, `TOUCHED` companies, and `RETRIEVED` /
        `CITED` evidence."""
        if trace_id is None:
            return None

        async def write() -> str:
            graph, reasoning = self.client.graph, self.client.reasoning
            s = await reasoning.add_step(
                trace_id, thought=step.thought or None, action=step.action or None,
                observation=step.observation or None,
            )
            step_id = str(s.id)
            await graph.execute_write(_STEP_PROPERTIES, {
                "step_id": step_id, "node": step.node, "duration_ms": step.duration_ms,
                "tickers": list(step.tickers),
            })
            if step.cited:
                await self._link(step_id, "CITED", step.cited)
            for call in step.tool_calls:
                tc = await reasoning.record_tool_call(
                    s.id, call.tool, call.args, result=call.outcome,
                    status=ToolCallStatus(call.status),
                )
                if call.evidence:
                    await self._link(str(tc.id), "RETRIEVED", call.evidence)
            return step_id

        return self._safe(f"add_step({step.node})", write())

    async def _link(self, node_id: str, rel: str, items: Sequence["Evidence"]) -> None:
        if rel not in ("RETRIEVED", "CITED"):
            raise ValueError(rel)
        chunk_ids, facts = evidence_keys(items)
        if chunk_ids:
            await self.client.graph.execute_write(
                _LINK_CHUNKS % {"rel": rel}, {"node_id": node_id, "chunk_ids": chunk_ids}
            )
        if facts:
            await self.client.graph.execute_write(
                _LINK_FACTS % {"rel": rel}, {"node_id": node_id, "facts": facts}
            )

    def complete_trace(self, trace_id: str | None, outcome: "RunOutcome") -> None:
        if trace_id is None:
            return
        self._safe("complete_trace", self.client.reasoning.complete_trace(
            trace_id,
            outcome=TraceOutcome(success=outcome.success, summary=outcome.summary,
                                 error_kind=outcome.error_kind, metrics=outcome.metrics),
        ))

    # conversation and entities

    def add_message(
        self, *, session_id: str, role: str, content: str, mentions: Sequence[str] = ()
    ) -> str | None:
        """Store a conversation message; with `extract`, the library extracts its entities and
        relations. `mentions` (tickers) are linked to their `:Company` nodes as well."""

        async def write() -> str:
            message = await self.client.short_term.add_message(
                session_id, role, content, extract_entities=self.extract,
            )
            await self.client.graph.execute_write(
                _MENTIONS, {"message_id": str(message.id), "tickers": list(mentions)}
            )
            return str(message.id)

        return self._safe("add_message", write())

    def link_trace_to_message(self, trace_id: str | None, message_id: str | None) -> None:
        """`(:ReasoningTrace)-[:INITIATED_BY]->(:Message)`."""
        if trace_id and message_id:
            self._safe("link_trace_to_message",
                       self.client.reasoning.link_trace_to_message(trace_id, message_id))
