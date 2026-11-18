import pytest

from agentic_patterns.common.questions import QUESTIONS, question_by_id
from agentic_patterns.common.retrieval import (
    FILTERED_VECTOR_SEARCH,
    REPORTED_CONCEPTS,
    SEARCH_CONCEPTS,
    VECTOR_SEARCH,
    ReportedFact,
    RetrievedChunk,
    dedupe_chunks,
    find_concepts,
    fulltext_terms,
    get_facts,
    vector_search,
)
from agentic_patterns.edgar import metric_concepts


class FakeRunner:
    """Records each query and returns canned rows."""

    def __init__(self, rows=()):
        self.rows = list(rows)
        self.calls = []

    def __call__(self, cypher, params):
        self.calls.append((cypher, params))
        return self.rows


def _chunk(id_, text, fy=2025):
    return RetrievedChunk(id_, text, "TSLA", fy, "1A", "Risk Factors", 0.9)


def test_vector_search_uses_the_index_only_without_filters():
    run = FakeRunner()
    vector_search([0.1, 0.2], k=3, run=run)
    vector_search([0.1, 0.2], k=3, tickers=["TSLA"], run=run)
    (first, p1), (second, p2) = run.calls
    assert first == VECTOR_SEARCH and p1 == {"k": 3, "vector": [0.1, 0.2]}
    assert second == FILTERED_VECTOR_SEARCH
    assert p2["tickers"] == ["TSLA"] and p2["fiscal_years"] is None


def test_vector_search_returns_chunks_with_a_source():
    row = {"id": "a#0001", "text": "Cells.", "ticker": "TSLA", "fiscal_year": 2025, "item": "1A",
           "section": "Risk Factors", "score": 0.9}
    [chunk] = vector_search([0.1], run=FakeRunner([row]))
    assert chunk.source == "TSLA FY2025 10-K, Item 1A Risk Factors"


def test_dedupe_chunks_drops_repeated_ids_and_texts():
    chunks = [
        _chunk("a#1", "We depend on  Panasonic."),
        _chunk("b#7", "we depend on Panasonic.", fy=2024),  # same paragraph, next year's 10-K
        _chunk("a#1", "We depend on Panasonic."),
        _chunk("a#2", "Lithium prices."),
    ]
    assert [c.id for c in dedupe_chunks(chunks)] == ["a#1", "a#2"]


@pytest.mark.parametrize(
    ("metric", "head"),
    [
        ("capex", "PaymentsToAcquirePropertyPlantAndEquipment"),
        ("Net  Income", "NetIncomeLoss"),
        ("R&D", "ResearchAndDevelopmentExpense"),
        ("number of stores", None),
    ],
)
def test_metric_concepts(metric, head):
    found = metric_concepts(metric)
    assert (found[0] if found else None) == head
    if head:
        assert len(found) > 1  # the equivalents follow


def test_find_concepts_keeps_the_preferred_order_for_known_metrics():
    run = FakeRunner([
        {"concept": "Revenues", "label": "Revenues"},
        {"concept": "RevenueFromContractWithCustomerExcludingAssessedTax", "label": "Net sales"},
    ])
    found = find_concepts("revenue", "WMT", run=run)
    assert [c["concept"] for c in found] == [
        "RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues"
    ]
    assert run.calls[0][0] == REPORTED_CONCEPTS


def test_find_concepts_falls_back_to_fulltext():
    run = FakeRunner([{"concept": "NumberOfStores", "label": "Number of Stores", "score": 5.3}])
    assert find_concepts("number of stores", "HD", run=run) == [
        {"concept": "NumberOfStores", "label": "Number of Stores"}
    ]
    cypher, params = run.calls[0]
    assert cypher == SEARCH_CONCEPTS and params["terms"] == "number of stores"


def test_fulltext_terms_drop_lucene_operators_and_expand_synonyms():
    assert fulltext_terms("R&D: (total)") == "r d total research development expense"
    assert fulltext_terms("&&") == ""


def test_get_facts_needs_concepts():
    run = FakeRunner()
    assert get_facts("WMT", [], run=run) == [] and run.calls == []


def test_reported_fact_display():
    fact = ReportedFact("WMT", "NetIncomeLoss", "Net income", 2025, 19_436e6, "USD", "2025-01-31")
    assert fact.display_value() == "$19,436M"
    assert fact.source == "WMT FY2025 NetIncomeLoss (XBRL)"
    shares = ReportedFact("WMT", "X", "Shares", 2025, 8_000_000, "shares", "2025-01-31")
    assert shares.display_value() == "8e+06 shares"


def test_question_set():
    assert [q.id for q in QUESTIONS] == ["q1", "q2", "q3", "q4", "q5", "q6"]
    assert {q.kind for q in QUESTIONS} == {
        "figure", "text", "multi_year", "comparison", "out_of_scope", "unanswerable"
    }
    assert question_by_id("q5").expected_status == "out_of_scope"
    with pytest.raises(KeyError):
        question_by_id("q99")
