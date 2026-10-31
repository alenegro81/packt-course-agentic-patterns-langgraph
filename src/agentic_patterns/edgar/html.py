"""Inline-XBRL clean-up for EDGAR HTML filings.

Inline-XBRL 10-Ks carry machine-readable facts that are never rendered: an `<ix:header>` block
(hidden facts, contexts, units), usually wrapped in a `display:none` div. Their text
("us-gaap:...", "iso4217:USD", member lists) turns into junk passages if it reaches chunking or
an LLM prompt.

Adapted from graphrag-benchmark `services/edgar/html.py`.
"""

from typing import Any

# Tag names as BeautifulSoup reports them with both lxml and html.parser.
IXBRL_HIDDEN_TAGS = frozenset({"ix:header", "ix:hidden"})


def strip_hidden_ixbrl(soup: Any) -> int:
    """Remove `ix:header`/`ix:hidden` subtrees and `display:none` elements from `soup` in place.
    Returns the number of subtrees removed."""
    removed = 0
    for tag in soup.find_all(lambda t: t.name in IXBRL_HIDDEN_TAGS):
        if tag.decomposed:
            continue
        tag.decompose()
        removed += 1
    for tag in soup.find_all(style=True):
        if tag.decomposed:
            continue
        if "display:none" in (tag.get("style") or "").replace(" ", "").lower():
            tag.decompose()
            removed += 1
    return removed
