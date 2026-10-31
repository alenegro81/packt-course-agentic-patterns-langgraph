"""Unit tests for the inline-XBRL clean-up (edgar/html.py)."""

from bs4 import BeautifulSoup

from agentic_patterns.edgar.html import strip_hidden_ixbrl


def test_hidden_ixbrl_and_display_none_are_removed():
    html = (
        "<html><body>"
        '<div style="display: none"><ix:header>us-gaap:Revenues iso4217:USD</ix:header></div>'
        "<ix:hidden>dei:EntityCentralIndexKey</ix:hidden>"
        "<p>Item 7. Management's Discussion and Analysis</p>"
        "</body></html>"
    )
    soup = BeautifulSoup(html, "html.parser")
    # ix:header, ix:hidden, then the emptied display:none wrapper
    assert strip_hidden_ixbrl(soup) == 3
    assert soup.get_text(strip=True) == "Item 7. Management's Discussion and Analysis"
