"""The course dataset (Module 0): SEC EDGAR filings and figures for five companies, turned into a
small Neo4j graph.

Two stages (ADR-0003), run through `scripts/build_dataset.py`:

* `fetch` (`dataset.fetch`): EDGAR -> `data/processed/` (companies, filings, chunks, facts as
  JSON Lines). Needs the network and `EDGAR_USER_AGENT`.
* `load` (`dataset.load`): `data/processed/` -> Neo4j, with local embeddings. Offline.

The graph:

    (:Company)-[:FILED]->(:Filing)-[:HAS_SECTION]->(:Section)-[:HAS_CHUNK]->(:Chunk)
    (:Chunk)-[:NEXT]->(:Chunk)
    (:Company)-[:REPORTED]->(:Fact)-[:REPORTED_IN]->(:Filing)   # REPORTED_IN when the filing is loaded
"""
