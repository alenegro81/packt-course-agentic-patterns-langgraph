import pytest

from agentic_patterns.dataset.chunking import (
    COVER_ITEM,
    Section,
    chunk_section,
    html_to_text,
    make_splitter,
    parse_item_heading,
    split_items,
)


def words(text: str) -> int:
    return len(text.split())


# ---------------------------------------------------------------------------
# html_to_text
# ---------------------------------------------------------------------------


def test_blocks_become_lines_and_inline_tags_do_not():
    html = "<div>Revenue was <span>$648</span> billion.</div><p>Second</p>"
    assert html_to_text(html) == "Revenue was $648 billion.\nSecond"


def test_table_rows_become_one_line_with_currency_and_brackets_joined():
    html = """<table>
      <tr><td>Net sales</td><td>$</td><td>648,125</td><td></td></tr>
      <tr><td>Change</td><td>(</td><td>1.2</td><td>)%</td></tr>
    </table>"""
    assert html_to_text(html) == "Net sales | $648,125\nChange | (1.2)%"


def test_hidden_ixbrl_page_numbers_and_toc_headers_are_dropped():
    html = """<div style="display:none"><ix:header>us-gaap:Revenues</ix:header></div>
      <div>Table of Contents</div><div>Body text</div><div>42</div>"""
    assert html_to_text(html) == "Body text"


# ---------------------------------------------------------------------------
# Item headings
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("line", "item"),
    [
        ("Item 1A. Risk Factors.", "1A"),
        ("ITEM 7. MANAGEMENT'S DISCUSSION", "7"),
        ("Item 1B, 1C", "1B"),  # running page header
        ("Item 7 | Management's Discussion | 25", "7"),  # table-of-contents row
        ("Items 9C", "9C"),
        ("Item 17. Not a 10-K item", None),
        ("Item 1 of our agreement says " + "x" * 200, None),  # prose, not a heading
        ("See Item 7 for details", None),
    ],
)
def test_parse_item_heading(line, item):
    assert parse_item_heading(line) == item


def _filing(*lines: str) -> str:
    return "\n".join(lines)


def test_table_of_contents_goes_to_the_cover_section():
    text = _filing(
        "FORM 10-K",
        "Item 1 | Business | 3",
        "Item 1A | Risk Factors | 9",
        "Item 7 | MD&A | 20",
        "Item 1. Business",
        "We sell things. " * 20,
        "Item 1A. Risk Factors",
        "Things may go wrong.",
        "Item 7. MD&A",
        "Sales grew.",
    )
    sections = split_items(text)
    assert [s.item for s in sections] == [COVER_ITEM, "1", "1A", "7"]
    assert "Item 7 | MD&A | 20" in sections[0].text
    assert sections[1].text.startswith("Item 1. Business")
    assert sections[3].title.startswith("Management's Discussion")


def test_repeated_heading_continues_the_open_section():
    text = _filing(
        "Item 1. Business", "Part one.",
        "Item 1A. Risk Factors", "Risk one.",
        "Item 1A", "Risk two.",  # running header on the next page
        "Item 7. MD&A", "Sales.",
        "Item 1A", "A late cross-reference line.",  # already seen: stays in Item 7
    )
    sections = split_items(text)
    assert [s.item for s in sections] == ["1", "1A", "7"]
    assert "Risk two." in sections[1].text
    assert "A late cross-reference line." in sections[2].text


def test_document_without_item_1_is_one_cover_section():
    sections = split_items("Exhibit 21\nSubsidiaries of the registrant")
    assert [(s.item, s.text) for s in sections] == [
        (COVER_ITEM, "Exhibit 21\nSubsidiaries of the registrant")
    ]
    assert split_items("") == []


# ---------------------------------------------------------------------------
# Chunks
# ---------------------------------------------------------------------------


def test_chunks_respect_the_token_limit_and_keep_all_text():
    paragraph = " ".join(f"w{i}" for i in range(30))
    section = Section("7", "MD&A", "\n".join([paragraph] * 10))
    chunks = chunk_section(section, make_splitter(words, max_tokens=50, overlap=0))
    assert all(words(c) <= 50 for c in chunks)
    assert sum(words(c) for c in chunks) == 300


def test_short_section_is_one_chunk():
    section = Section("1B", "Unresolved Staff Comments", "Item 1B.\nNot applicable.")
    assert chunk_section(section, make_splitter(words)) == ["Item 1B.\nNot applicable."]
