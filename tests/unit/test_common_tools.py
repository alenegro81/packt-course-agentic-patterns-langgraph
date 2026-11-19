import re

import pytest
from neo4j.exceptions import ClientError

from agentic_patterns.common import retrieval, tools
from agentic_patterns.common.tools import (
    MODULE_2_STRATEGY_PROMPT,
    MODULE_2_TOOLS,
    ToolResult,
    covered_years,
    item_code,
    render_item,
    resolve_companies,
    tool_catalogue,
)
from tests.unit.llm_fakes import chunk, fact


class Recorder:
    """Stands in for a retrieval function: records its arguments, returns `value`."""

    def __init__(self, value):
        self.value = value
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append(args)
        return self.value


def call(tool, **args):
    """Invoke a tool as the model would and return (content, artifact)."""
    message = tool.invoke({"type": "tool_call", "id": "1", "name": tool.name, "args": args})
    return message.content, message.artifact


def test_render_puts_notes_first_and_a_ref_on_every_item():
    text = ToolResult([fact(), chunk(7)], ["a note"]).render()
    assert text.startswith("a note\n\n[WMT FY2025 NetIncomeLoss] Net income: $19,436M")
    assert "[TSLA FY2025 10-K Item 1A #0007] Risk Factors\npassage 7" in text
    assert ToolResult().render() == "No results."
    assert render_item(fact()).endswith("period ended 2025-01-31")


def test_resolve_companies():
    assert resolve_companies(None) == (None, [])
    tickers, notes = resolve_companies(["Walmart Inc.", "wmt", "Apple", "NVDA"])
    assert tickers == ["WMT", "NVDA"]
    assert len(notes) == 1 and notes[0].startswith("'Apple' is not a course company")


def test_covered_years():
    assert covered_years(None, (2023, 2024, 2025), "10-K text") == (None, [])
    years, notes = covered_years([2025, 2015, 2023, 2025], (2023, 2024, 2025), "10-K text")
    assert years == [2023, 2025]
    assert notes == ["No 10-K text for FY2015: the course has 10-K text for FY2023-FY2025 only."]


@pytest.mark.parametrize("raw", ["1A", "1a", "Item 1A", "ITEM 1A.", " item 1a: "])
def test_item_code(raw):
    assert item_code(raw) == "1A"


def test_semantic_search_filters_and_caps_k(monkeypatch):
    search = Recorder([chunk(1)])
    monkeypatch.setattr(retrieval, "search_chunks", search)
    content, result = call(tools.semantic_search, query="cells", companies=["Tesla"],
                           fiscal_years=[2025], k=50)
    assert search.calls == [("cells", tools.MAX_K, ["TSLA"], [2025])]
    assert result.items == [chunk(1)] and content.startswith("[TSLA FY2025 10-K Item 1A #0001]")


def test_semantic_search_skips_the_search_when_nothing_is_covered(monkeypatch):
    search = Recorder([chunk(1)])
    monkeypatch.setattr(retrieval, "search_chunks", search)
    content, result = call(tools.semantic_search, query="revenue", companies=["Apple"])
    assert search.calls == [] and result.items == []
    assert "not a course company" in content
    _, result = call(tools.semantic_search, query="revenue", fiscal_years=[2015])
    assert search.calls == [] and "FY2015" in result.notes[0]


def test_fulltext_search_turns_bad_lucene_into_a_note(monkeypatch):
    def bad_syntax(*args):
        raise ClientError("Encountered <EOF>")

    monkeypatch.setattr(retrieval, "fulltext_chunks", bad_syntax)
    content, result = call(tools.fulltext_search, query="battery AND (")
    assert content.startswith("Invalid Lucene query 'battery AND ('") and result.items == []


def test_read_section_says_where_to_read_on(monkeypatch):
    page = Recorder(([chunk(80), chunk(81)], 49))
    monkeypatch.setattr(retrieval, "section_chunks", page)
    _, result = call(tools.read_section, company="Walmart", fiscal_year=2024,
                     item="Item 1A", start=10)
    assert page.calls == [("WMT", 2024, "1A", 10, tools.SECTION_PAGE)]
    [note] = result.notes
    assert note == ("Item 1A of the WMT FY2024 10-K has 49 passages; these are 10-11. "
                    "Call again with start=12 to read on.")


def test_read_section_has_no_note_on_the_last_page(monkeypatch):
    monkeypatch.setattr(retrieval, "section_chunks", Recorder(([chunk(1)], 1)))
    _, result = call(tools.read_section, company="WMT", fiscal_year=2024, item="1C")
    assert result.notes == [] and len(result.items) == 1


def test_read_section_lists_the_items_when_the_item_is_unknown(monkeypatch):
    monkeypatch.setattr(retrieval, "section_chunks", Recorder(([], 0)))
    monkeypatch.setattr(retrieval, "list_sections", Recorder([
        {"item": "1", "title": "Business", "chunks": 23},
        {"item": "1A", "title": "Risk Factors", "chunks": 49},
    ]))
    content, _ = call(tools.read_section, company="WMT", fiscal_year=2024, item="9Z")
    assert content == "WMT FY2024 10-K has no Item '9Z'. Its Items: 1 Business; 1A Risk Factors."


def test_read_section_outside_the_text_years(monkeypatch):
    page = Recorder(([], 0))
    monkeypatch.setattr(retrieval, "section_chunks", page)
    content, _ = call(tools.read_section, company="WMT", fiscal_year=2019, item="7")
    assert page.calls == [] and "No 10-K text for FY2019" in content


def test_find_concepts_lists_candidates_as_a_note(monkeypatch):
    monkeypatch.setattr(retrieval, "find_concepts", Recorder([
        {"concept": "PaymentsToAcquireProductiveAssets",
         "label": "Payments to Acquire Productive Assets"},
    ]))
    content, result = call(tools.find_concepts, company="Home Depot", metric="capex")
    assert result.items == []
    assert content == ("Concepts HD reported for 'capex', best first: "
                       "PaymentsToAcquireProductiveAssets (Payments to Acquire Productive Assets).")
    monkeypatch.setattr(retrieval, "find_concepts", Recorder([]))
    content, _ = call(tools.find_concepts, company="HD", metric="widgets")
    assert content.startswith("No concept found for 'widgets'")


def test_get_figures_names_what_it_did_not_find(monkeypatch):
    facts = Recorder([fact()])
    monkeypatch.setattr(retrieval, "get_facts", facts)
    _, result = call(tools.get_figures, company="Walmart", concepts=["NetIncomeLoss", "Foo"],
                     fiscal_years=[2025, 2014])
    assert facts.calls == [("WMT", ["NetIncomeLoss", "Foo"], [2025])]
    assert result.items == [fact()]
    assert result.notes == [
        "No reported figures for FY2014: the course has reported figures for FY2016-FY2025 only.",
        "No values for Foo from WMT in FY2025: check the names with find_concepts.",
    ]


def test_every_tool_documents_its_source_and_coverage():
    for tool in MODULE_2_TOOLS:
        assert "Source:" in tool.description, tool.name
        assert re.search(r"20(16|23)-2025", tool.description), tool.name


def test_the_strategy_prompt_names_only_bound_tools():
    """Convention: each module binds exactly the tools its prompt mentions (SOURCE_MAP [S2.3])."""
    bound = {t.name for t in MODULE_2_TOOLS}
    named = set(re.findall(r"\b[a-z]+_[a-z_]+\b", MODULE_2_STRATEGY_PROMPT))
    assert named == bound


def test_tool_catalogue():
    catalogue = tool_catalogue(MODULE_2_TOOLS)
    assert catalogue.count("\n- ") == len(MODULE_2_TOOLS) - 1
    assert catalogue.startswith("- semantic_search: Search the text")
