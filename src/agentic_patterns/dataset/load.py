"""Stage 2 of the dataset build: `data/processed/` -> Neo4j (ADR-0003). Offline: no EDGAR
access; the embedding model is downloaded once.

    (:Company {cik, ticker, name, fiscal_year_end, group})
      -[:FILED]->(:Filing {accession_number, form, fiscal_year, period_end, filing_date, url})
      -[:HAS_SECTION]->(:Section {id, item, title, order})
      -[:HAS_CHUNK]->(:Chunk {id, text, sequence, ticker, fiscal_year, item, embedding})
    (:Chunk)-[:NEXT]->(:Chunk)                       # document order within a filing
    (:Company)-[:REPORTED]->(:Fact {concept, unit, fiscal_year, value, ...})
    (:Fact)-[:OF_CONCEPT]->(:Concept {id, name, label, description})
    (:Fact)-[:REPORTED_IN]->(:Filing)                # when that filing's text is in the dataset

Chunks carry `ticker`, `fiscal_year` and `item` as properties as well, so a vector or fulltext
search can filter without a traversal. Every write is a MERGE: loading twice changes nothing.

Adapted from "Beyond GraphRAG" `ingestion/schema.py` and `ingestion/graph_writer.py`.
"""

import logging
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

from agentic_patterns.clients import run_query
from agentic_patterns.dataset.fetch import FILES, processed_dir, read_jsonl

logger = logging.getLogger(__name__)

LABELS = ("Company", "Filing", "Section", "Chunk", "Fact", "Concept")
BATCH = 500

CONSTRAINTS = [
    "CREATE CONSTRAINT company_cik IF NOT EXISTS FOR (n:Company) REQUIRE n.cik IS UNIQUE",
    (
        "CREATE CONSTRAINT filing_accession IF NOT EXISTS "
        "FOR (n:Filing) REQUIRE n.accession_number IS UNIQUE"
    ),
    "CREATE CONSTRAINT section_id IF NOT EXISTS FOR (n:Section) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (n:Chunk) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT fact_id IF NOT EXISTS FOR (n:Fact) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT concept_id IF NOT EXISTS FOR (n:Concept) REQUIRE n.id IS UNIQUE",
]
INDEXES = [
    "CREATE INDEX company_ticker IF NOT EXISTS FOR (n:Company) ON (n.ticker)",
    "CREATE INDEX chunk_filter IF NOT EXISTS FOR (n:Chunk) ON (n.ticker, n.fiscal_year)",
    "CREATE INDEX fact_lookup IF NOT EXISTS FOR (n:Fact) ON (n.ticker, n.concept, n.fiscal_year)",
    "CREATE FULLTEXT INDEX chunk_text IF NOT EXISTS FOR (n:Chunk) ON EACH [n.text]",
    (
        "CREATE FULLTEXT INDEX concept_text IF NOT EXISTS "
        "FOR (n:Concept) ON EACH [n.name, n.label, n.description]"
    ),
]


def vector_index_statement(dimensions: int) -> str:
    return (
        "CREATE VECTOR INDEX chunk_embedding IF NOT EXISTS FOR (n:Chunk) ON n.embedding "
        f"OPTIONS {{indexConfig: {{`vector.dimensions`: {dimensions}, "
        "`vector.similarity_function`: 'cosine'}}"
    )


def apply_schema(dimensions: int) -> None:
    """Constraints, lookup and fulltext indexes, and the vector index sized to the embedding
    model. A vector index of another size (an earlier model) is dropped and recreated."""
    existing = run_query(
        "SHOW INDEXES YIELD name, options WHERE name = 'chunk_embedding' RETURN options"
    )
    if existing:
        current = existing[0]["options"]["indexConfig"]["vector.dimensions"]
        if current != dimensions:
            logger.info("chunk_embedding is %d-dim, model is %d-dim: recreating", current, dimensions)
            run_query("DROP INDEX chunk_embedding IF EXISTS")
    for statement in CONSTRAINTS + INDEXES + [vector_index_statement(dimensions)]:
        run_query(statement)


def reset() -> None:
    """Delete every node of the course dataset (other data in the database is left alone)."""
    for label in LABELS:
        while run_query(
            f"MATCH (n:{label}) WITH n LIMIT 5000 DETACH DELETE n RETURN count(*) AS n"
        )[0]["n"]:
            pass


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------


def batched(rows: Sequence[Any], size: int) -> Iterator[Sequence[Any]]:
    for start in range(0, len(rows), size):
        yield rows[start : start + size]


def _write(cypher: str, rows: Sequence[dict[str, Any]]) -> None:
    for batch in batched(rows, BATCH):
        run_query(cypher, {"rows": batch})


def load_companies(rows: Sequence[dict[str, Any]]) -> None:
    _write(
        """
        UNWIND $rows AS row
        MERGE (c:Company {cik: row.cik})
        SET c.ticker = row.ticker, c.name = row.name, c.sec_name = row.sec_name,
            c.fiscal_year_end = row.fiscal_year_end, c.group = row.group
        """,
        rows,
    )


def load_filings(rows: Sequence[dict[str, Any]]) -> None:
    _write(
        """
        UNWIND $rows AS row
        MATCH (c:Company {cik: row.cik})
        MERGE (f:Filing {accession_number: row.accession_number})
        SET f.form = row.form, f.ticker = row.ticker, f.fiscal_year = row.fiscal_year,
            f.period_end = date(row.period_end), f.filing_date = date(row.filing_date),
            f.url = row.url
        MERGE (c)-[:FILED]->(f)
        """,
        rows,
    )


def load_sections(rows: Sequence[dict[str, Any]]) -> None:
    _write(
        """
        UNWIND $rows AS row
        MATCH (f:Filing {accession_number: row.accession_number})
        MERGE (s:Section {id: row.id})
        SET s.item = row.item, s.title = row.title, s.order = row.order,
            s.ticker = row.ticker, s.fiscal_year = row.fiscal_year,
            s.chunk_count = row.chunk_count
        MERGE (f)-[:HAS_SECTION]->(s)
        """,
        rows,
    )


def load_chunks(
    rows: Sequence[dict[str, Any]],
    embed: Callable[[Sequence[str]], list[list[float]]],
    batch_size: int = 256,
) -> None:
    """Chunks with their embeddings, then NEXT links in document order."""
    cypher = """
        UNWIND $rows AS row
        MATCH (s:Section {id: row.section_id})
        MERGE (c:Chunk {id: row.id})
        SET c.text = row.text, c.sequence = row.sequence, c.ticker = row.ticker,
            c.fiscal_year = row.fiscal_year, c.item = row.item,
            c.accession_number = row.accession_number, c.embedding = row.embedding
        MERGE (s)-[:HAS_CHUNK]->(c)
        """
    for i, batch in enumerate(batched(rows, batch_size), start=1):
        vectors = embed([r["text"] for r in batch])
        run_query(cypher, {"rows": [{**r, "embedding": v} for r, v in zip(batch, vectors)]})
        logger.info("  chunks: %d / %d", min(i * batch_size, len(rows)), len(rows))
    run_query(
        """
        MATCH (f:Filing)-[:HAS_SECTION]->(:Section)-[:HAS_CHUNK]->(c:Chunk)
        WITH f, c ORDER BY c.sequence
        WITH f, collect(c) AS chunks
        UNWIND range(0, size(chunks) - 2) AS i
        WITH chunks[i] AS a, chunks[i + 1] AS b
        MERGE (a)-[:NEXT]->(b)
        """
    )


def load_concepts(rows: Sequence[dict[str, Any]]) -> None:
    _write(
        """
        UNWIND $rows AS row
        MERGE (k:Concept {id: row.id})
        SET k.taxonomy = row.taxonomy, k.name = row.name, k.label = row.label,
            k.description = row.description
        """,
        rows,
    )


def load_facts(rows: Sequence[dict[str, Any]]) -> None:
    _write(
        """
        UNWIND $rows AS row
        MATCH (c:Company {cik: row.cik})
        MATCH (k:Concept {id: row.concept_id})
        MERGE (x:Fact {id: row.id})
        SET x.ticker = row.ticker, x.concept = row.concept, x.label = row.label,
            x.unit = row.unit, x.fiscal_year = row.fiscal_year,
            x.company_fiscal_year = row.company_fiscal_year,
            x.period_start = date(row.period_start), x.period_end = date(row.period_end),
            x.value = row.value, x.accession_number = row.accession_number, x.form = row.form,
            x.filed = date(row.filed), x.restated_value = row.restated_value,
            x.restated_accession = row.restated_accession
        MERGE (c)-[:REPORTED]->(x)
        MERGE (x)-[:OF_CONCEPT]->(k)
        WITH x, row
        MATCH (f:Filing {accession_number: row.accession_number})
        MERGE (x)-[:REPORTED_IN]->(f)
        """,
        rows,
    )


def load_all(in_dir: Path | None = None, clear: bool = False) -> dict[str, int]:
    """Load every processed file into Neo4j. Returns the node counts afterwards."""
    from agentic_patterns.embeddings import embed_texts, embedding_dimensions

    in_dir = in_dir or processed_dir()
    data = {name: list(read_jsonl(in_dir / f"{name}.jsonl")) for name in FILES}
    if clear:
        logger.info("Deleting the existing course nodes")
        reset()
    apply_schema(embedding_dimensions())
    load_companies(data["companies"])
    load_filings(data["filings"])
    load_sections(data["sections"])
    load_chunks(data["chunks"], embed_texts)
    load_concepts(data["concepts"])
    load_facts(data["facts"])
    return {
        label: run_query(f"MATCH (n:{label}) RETURN count(n) AS n")[0]["n"] for label in LABELS
    }
