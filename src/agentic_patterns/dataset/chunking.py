"""10-K HTML -> plain text -> Item sections -> chunks of at most ~450 tokens.

Deliberately simple (ingestion was taught in "Beyond GraphRAG"): no layout analysis, just text
lines. Tables become one line per row with cells separated by " | ", so figures stay next to
their labels.

Item detection follows graphrag-benchmark `services/document_items.py`: a line that starts with
"Item 7." is a heading; the table of contents repeats every heading, so the body starts at the
"Item 1" heading followed by the most text, and everything before it is the cover section. After
that, each Item's first heading wins; a repeated heading (a running page header) continues the
open section. Item titles are the standard Form 10-K titles, so they are the same for every
company.

Pure functions; the token counter is injected, so tests need no tokenizer.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass

from bs4 import BeautifulSoup, NavigableString
from langchain_text_splitters import RecursiveCharacterTextSplitter

from agentic_patterns.edgar import strip_hidden_ixbrl

MAX_CHUNK_TOKENS = 450
CHUNK_OVERLAP_TOKENS = 50

COVER_ITEM = "0"
TEN_K_ITEMS: dict[str, str] = {
    COVER_ITEM: "Cover page and table of contents",
    "1": "Business",
    "1A": "Risk Factors",
    "1B": "Unresolved Staff Comments",
    "1C": "Cybersecurity",
    "2": "Properties",
    "3": "Legal Proceedings",
    "4": "Mine Safety Disclosures",
    "5": "Market for Registrant's Common Equity, Related Stockholder Matters and Issuer "
         "Purchases of Equity Securities",
    "6": "[Reserved]",
    "7": "Management's Discussion and Analysis of Financial Condition and Results of Operations",
    "7A": "Quantitative and Qualitative Disclosures About Market Risk",
    "8": "Financial Statements and Supplementary Data",
    "9": "Changes in and Disagreements with Accountants on Accounting and Financial Disclosure",
    "9A": "Controls and Procedures",
    "9B": "Other Information",
    "9C": "Disclosure Regarding Foreign Jurisdictions that Prevent Inspections",
    "10": "Directors, Executive Officers and Corporate Governance",
    "11": "Executive Compensation",
    "12": "Security Ownership of Certain Beneficial Owners and Management and Related "
          "Stockholder Matters",
    "13": "Certain Relationships and Related Transactions, and Director Independence",
    "14": "Principal Accountant Fees and Services",
    "15": "Exhibits and Financial Statement Schedules",
    "16": "Form 10-K Summary",
}

_ITEM_HEADING = re.compile(r"^items?\s*(\d{1,2}[a-c]?)\b", re.IGNORECASE)
_HEADING_MAX_CHARS = 200
_BLOCK_TAGS = ("p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6", "table")
_NOISE_LINE = re.compile(r"^(\d{1,3}|table of contents|page)$", re.IGNORECASE)


@dataclass(frozen=True)
class Section:
    item: str
    title: str
    text: str


# ---------------------------------------------------------------------------
# HTML -> text
# ---------------------------------------------------------------------------


def _row_cells(row) -> list[str]:
    """Cell texts of a table row; currency signs, closing brackets and percent signs that a
    filing puts in cells of their own are joined to the figure they belong to."""
    cells: list[str] = []
    for cell in row.find_all(["td", "th"]):
        text = " ".join(cell.get_text(" ").split())
        if not text:
            continue
        if cells and (text in {")", "%", ")%"} or cells[-1] in {"$", "("}):
            cells[-1] += text
        else:
            cells.append(text)
    return cells


def html_to_text(html: bytes | str) -> str:
    """Readable text of a filing: one line per block, one line per table row, hidden inline-XBRL
    removed, page numbers and "Table of Contents" running headers dropped."""
    soup = BeautifulSoup(html, "html.parser")
    strip_hidden_ixbrl(soup)
    for tag in soup.find_all(["script", "style", "head"]):
        tag.decompose()
    for row in soup.find_all("tr"):
        row.replace_with(NavigableString("\n" + " | ".join(_row_cells(row)) + "\n"))
    for br in soup.find_all("br"):
        br.replace_with(NavigableString("\n"))
    for block in soup.find_all(_BLOCK_TAGS):
        block.insert_after(NavigableString("\n"))
    lines = (" ".join(line.replace("\xa0", " ").split()) for line in soup.get_text().splitlines())
    return "\n".join(line for line in lines if line and not _NOISE_LINE.match(line))


# ---------------------------------------------------------------------------
# Text -> Item sections
# ---------------------------------------------------------------------------


def parse_item_heading(line: str) -> str | None:
    """'1A' for "ITEM 1A. RISK FACTORS" (or "Item 1A | Risk Factors | 12"), when the item is a
    Form 10-K Item; None for any other line."""
    if len(line) > _HEADING_MAX_CHARS:
        return None
    m = _ITEM_HEADING.match(line.strip())
    if not m:
        return None
    item = m.group(1).upper()
    return item if item in TEN_K_ITEMS and item != COVER_ITEM else None


def _body_start(headings: list[tuple[int, str]], lines: list[str]) -> int | None:
    """Line index of the "Item 1" heading followed by the most text before the next heading
    (so not the table-of-contents entry)."""
    best: tuple[int, int] | None = None  # (text size, line index)
    for k, (index, item) in enumerate(headings):
        if item != "1":
            continue
        end = headings[k + 1][0] if k + 1 < len(headings) else len(lines)
        size = sum(len(line) for line in lines[index + 1 : end])
        if best is None or size > best[0]:
            best = (size, index)
    return best[1] if best else None


def split_items(text: str) -> list[Section]:
    """The Item sections of a 10-K's text, in document order. The text before the body is the
    cover section (item "0"); a document without a recognisable "Item 1" is one cover section."""
    lines = text.splitlines()
    headings = [(i, item) for i, line in enumerate(lines) if (item := parse_item_heading(line))]
    start = _body_start(headings, lines)
    if start is None:
        return [Section(COVER_ITEM, TEN_K_ITEMS[COVER_ITEM], text)] if text.strip() else []

    sections: list[tuple[str, list[str]]] = []
    if start > 0:
        sections.append((COVER_ITEM, lines[:start]))
    seen: set[str] = set()
    for i, line in enumerate(lines[start:], start=start):
        item = parse_item_heading(line)
        if item is not None and item not in seen:
            seen.add(item)
            sections.append((item, [line]))
        else:  # body text, a repeated heading (running header), or a cross-reference
            sections[-1][1].append(line)
    return [
        Section(item, TEN_K_ITEMS[item], "\n".join(body))
        for item, body in sections
        if any(line.strip() for line in body)
    ]


# ---------------------------------------------------------------------------
# Sections -> chunks
# ---------------------------------------------------------------------------


def make_splitter(
    count_tokens: Callable[[str], int],
    max_tokens: int = MAX_CHUNK_TOKENS,
    overlap: int = CHUNK_OVERLAP_TOKENS,
) -> RecursiveCharacterTextSplitter:
    """Splits on paragraphs, then lines, sentences, words; sizes measured in tokens."""
    return RecursiveCharacterTextSplitter(
        chunk_size=max_tokens,
        chunk_overlap=overlap,
        length_function=count_tokens,
        separators=["\n\n", "\n", ". ", " ", ""],
        keep_separator="end",
    )


def chunk_section(section: Section, splitter: RecursiveCharacterTextSplitter) -> list[str]:
    """The section's text in chunks. A chunk's text is only what the filing says: the company,
    year and Item travel as properties of the chunk, not as a prefix."""
    return [c.strip() for c in splitter.split_text(section.text) if c.strip()]
