"""Retrieval over the course graph: 10-K chunks by similarity, by Lucene query or by Item, and
reported figures by concept.

Plain functions that return plain data, with no model call: the building blocks of the one-shot
RAG in Module 1 and of the tools in Module 2. Every function takes the query runner as a keyword
(`run=run_query`), so tests pass a fake one.

Graph schema: `dataset/load.py` and ADR-0004.
"""

import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from agentic_patterns.clients import run_query
from agentic_patterns.edgar import expand_concept_query, metric_concepts

Runner = Callable[[str, dict[str, Any]], list[dict[str, Any]]]

# ---------------------------------------------------------------------------
# Chunks
# ---------------------------------------------------------------------------

_CHUNK_FIELDS = """
MATCH (s:Section)-[:HAS_CHUNK]->(c)
RETURN c.id AS id, c.text AS text, c.ticker AS ticker, c.fiscal_year AS fiscal_year,
       c.item AS item, s.title AS section, score, c.sequence AS sequence
ORDER BY score DESC
"""

# No filter: ask the vector index (approximate nearest neighbours).
VECTOR_SEARCH = """
CALL db.index.vector.queryNodes('chunk_embedding', $k, $vector) YIELD node AS c, score
""" + _CHUNK_FIELDS

# With filters the candidates are few (one company's three 10-Ks: ~700 chunks), so they are
# scored exactly. Asking the index for the top k and filtering afterwards could return nothing.
FILTERED_VECTOR_SEARCH = """
MATCH (c:Chunk)
WHERE ($tickers IS NULL OR c.ticker IN $tickers)
  AND ($fiscal_years IS NULL OR c.fiscal_year IN $fiscal_years)
WITH c, vector.similarity.cosine(c.embedding, $vector) AS score
ORDER BY score DESC
LIMIT $k
""" + _CHUNK_FIELDS

# Lucene query over the chunk text; filters applied to the matches
FULLTEXT_SEARCH = """
CALL db.index.fulltext.queryNodes('chunk_text', $query) YIELD node AS c, score
WHERE ($tickers IS NULL OR c.ticker IN $tickers)
  AND ($fiscal_years IS NULL OR c.fiscal_year IN $fiscal_years)
WITH c, score
ORDER BY score DESC
LIMIT $k
""" + _CHUNK_FIELDS

# One Item of one 10-K in document order: `limit` chunks from position `start`, and the total
SECTION_CHUNKS = """
MATCH (:Company {ticker: $ticker})-[:FILED]->(:Filing {fiscal_year: $fiscal_year})
      -[:HAS_SECTION]->(s:Section {item: $item})-[:HAS_CHUNK]->(c)
WITH s, c
ORDER BY c.sequence
WITH s, collect(c) AS chunks
RETURN size(chunks) AS total,
       [c IN chunks[$start..$start + $limit] | c {.id, .text, .ticker, .fiscal_year, .item,
        .sequence, section: s.title, score: 0.0}] AS chunks
"""

LIST_SECTIONS = """
MATCH (:Company {ticker: $ticker})-[:FILED]->(:Filing {fiscal_year: $fiscal_year})
      -[:HAS_SECTION]->(s:Section)
RETURN s.item AS item, s.title AS title, s.chunk_count AS chunks
ORDER BY s.order
"""


@dataclass(frozen=True)
class RetrievedChunk:
    id: str
    text: str
    ticker: str
    fiscal_year: int
    item: str
    section: str
    score: float
    sequence: int = 0  # position in the filing

    @property
    def source(self) -> str:
        """'WMT FY2025 10-K, Item 1A Risk Factors'."""
        return f"{self.ticker} FY{self.fiscal_year} 10-K, Item {self.item} {self.section}"

    @property
    def ref(self) -> str:
        """'WMT FY2025 10-K Item 1A #0123': a short, readable citation handle for the model."""
        return f"{self.ticker} FY{self.fiscal_year} 10-K Item {self.item} #{self.sequence:04d}"


def vector_search(
    vector: Sequence[float],
    k: int = 5,
    tickers: Sequence[str] | None = None,
    fiscal_years: Sequence[int] | None = None,
    *,
    run: Runner = run_query,
) -> list[RetrievedChunk]:
    """The `k` chunks most similar to `vector`, optionally only from some companies (tickers)
    and fiscal years; most similar first."""
    params: dict[str, Any] = {"k": k, "vector": list(vector)}
    if tickers is None and fiscal_years is None:
        rows = run(VECTOR_SEARCH, params)
    else:
        params |= {
            "tickers": list(tickers) if tickers is not None else None,
            "fiscal_years": list(fiscal_years) if fiscal_years is not None else None,
        }
        rows = run(FILTERED_VECTOR_SEARCH, params)
    return [RetrievedChunk(**row) for row in rows]


def search_chunks(
    query: str,
    k: int = 5,
    tickers: Sequence[str] | None = None,
    fiscal_years: Sequence[int] | None = None,
    *,
    run: Runner = run_query,
) -> list[RetrievedChunk]:
    """`vector_search` for a text query, embedded with the model that embedded the chunks."""
    from agentic_patterns.embeddings import embed_query  # loads the ONNX model on first use

    return vector_search(embed_query(query), k, tickers, fiscal_years, run=run)


def fulltext_chunks(
    query: str,
    k: int = 5,
    tickers: Sequence[str] | None = None,
    fiscal_years: Sequence[int] | None = None,
    *,
    run: Runner = run_query,
) -> list[RetrievedChunk]:
    """The `k` chunks that best match the Lucene `query`, optionally only from some companies
    and fiscal years; best first. Invalid Lucene syntax raises the driver's `ClientError`."""
    params = {
        "query": query,
        "k": k,
        "tickers": list(tickers) if tickers is not None else None,
        "fiscal_years": list(fiscal_years) if fiscal_years is not None else None,
    }
    return [RetrievedChunk(**row) for row in run(FULLTEXT_SEARCH, params)]


def section_chunks(
    ticker: str,
    fiscal_year: int,
    item: str,
    start: int = 0,
    limit: int = 6,
    *,
    run: Runner = run_query,
) -> tuple[list[RetrievedChunk], int]:
    """Up to `limit` chunks of Item `item` of `ticker`'s FY`fiscal_year` 10-K, in document order
    from position `start`, and how many chunks the Item has (0 when there is no such Item)."""
    params = {"ticker": ticker, "fiscal_year": fiscal_year, "item": item, "start": start,
              "limit": limit}
    rows = run(SECTION_CHUNKS, params)
    if not rows:
        return [], 0
    return [RetrievedChunk(**c) for c in rows[0]["chunks"]], rows[0]["total"]


def list_sections(
    ticker: str, fiscal_year: int, *, run: Runner = run_query
) -> list[dict[str, Any]]:
    """The Items of `ticker`'s FY`fiscal_year` 10-K, in order: [{item, title, chunks}]."""
    return run(LIST_SECTIONS, {"ticker": ticker, "fiscal_year": fiscal_year})


def dedupe_chunks(chunks: Iterable[RetrievedChunk]) -> list[RetrievedChunk]:
    """One chunk per id and per text (consecutive 10-Ks repeat whole paragraphs), keeping the
    first seen; order preserved."""
    seen: set[str] = set()
    out = []
    for chunk in chunks:
        keys = {chunk.id, " ".join(chunk.text.split()).lower()}
        if keys & seen:
            continue
        seen |= keys
        out.append(chunk)
    return out


# ---------------------------------------------------------------------------
# Figures (XBRL facts)
# ---------------------------------------------------------------------------

# Which of a list of known concepts the company reported
REPORTED_CONCEPTS = """
MATCH (:Company {ticker: $ticker})-[:REPORTED]->(:Fact)-[:OF_CONCEPT]->(c:Concept)
WHERE c.name IN $concepts
RETURN DISTINCT c.name AS concept, c.label AS label
"""

# Concepts the company reported, ranked by the fulltext index over name, label and description
SEARCH_CONCEPTS = """
CALL db.index.fulltext.queryNodes('concept_text', $terms) YIELD node, score
WHERE EXISTS { (:Company {ticker: $ticker})-[:REPORTED]->(:Fact)-[:OF_CONCEPT]->(node) }
RETURN node.name AS concept, node.label AS label, score
ORDER BY score DESC
LIMIT $limit
"""

GET_FACTS = """
MATCH (:Company {ticker: $ticker})-[:REPORTED]->(f:Fact)
WHERE f.concept IN $concepts AND ($fiscal_years IS NULL OR f.fiscal_year IN $fiscal_years)
RETURN f.ticker AS ticker, f.concept AS concept, f.label AS label, f.fiscal_year AS fiscal_year,
       f.value AS value, f.unit AS unit, toString(f.period_end) AS period_end
ORDER BY concept, fiscal_year
"""


@dataclass(frozen=True)
class ReportedFact:
    ticker: str
    concept: str
    label: str
    fiscal_year: int
    value: float
    unit: str
    period_end: str

    @property
    def source(self) -> str:
        """'WMT FY2025 NetIncomeLoss (XBRL)'."""
        return f"{self.ticker} FY{self.fiscal_year} {self.concept} (XBRL)"

    @property
    def ref(self) -> str:
        """'WMT FY2025 NetIncomeLoss': a short, readable citation handle for the model."""
        return f"{self.ticker} FY{self.fiscal_year} {self.concept}"

    def display_value(self) -> str:
        """USD in millions ('$19,436M'); other units as reported."""
        if self.unit == "USD":
            return f"${self.value / 1e6:,.0f}M"
        return f"{self.value:,g} {self.unit}"


def fulltext_terms(metric: str) -> str:
    """A Lucene query for `metric`: its words plus the XBRL wording of analyst terms, any
    operator characters removed ("R&D" -> "r d research development expense")."""
    words = re.findall(r"[a-z0-9]+", expand_concept_query(metric).lower())
    return " ".join(dict.fromkeys(words))


def find_concepts(
    metric: str, ticker: str, limit: int = 3, *, run: Runner = run_query
) -> list[dict[str, Any]]:
    """The concepts `ticker` reported for `metric`, best first: [{concept, label}].

    A common line item ("capex", "net income") maps to its known concepts, in order of
    preference (`edgar.metric_concepts`); anything else goes to the fulltext index. Up to `limit`
    candidates, because a line item can have several (Walmart reports both `Revenues` and net
    sales)."""
    known = metric_concepts(metric)
    if known:
        rows = run(REPORTED_CONCEPTS, {"ticker": ticker, "concepts": known})
        return sorted(rows, key=lambda row: known.index(row["concept"]))[:limit]
    terms = fulltext_terms(metric)
    if not terms:
        return []
    rows = run(SEARCH_CONCEPTS, {"terms": terms, "ticker": ticker, "limit": limit})
    return [{"concept": row["concept"], "label": row["label"]} for row in rows]


def get_facts(
    ticker: str,
    concepts: Sequence[str],
    fiscal_years: Sequence[int] | None = None,
    *,
    run: Runner = run_query,
) -> list[ReportedFact]:
    """The annual values `ticker` reported for `concepts` (optionally only some fiscal years)."""
    if not concepts:
        return []
    params = {
        "ticker": ticker,
        "concepts": list(concepts),
        "fiscal_years": list(fiscal_years) if fiscal_years is not None else None,
    }
    return [ReportedFact(**row) for row in run(GET_FACTS, params)]
