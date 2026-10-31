"""The seam between EDGAR and the code that reads it.

Everything in `agentic_patterns.edgar` that reads EDGAR (the filing index, company facts, CIK
resolution) needs only these two calls, so any object that provides them can stand in for
`EdgarClient`: recorded fixtures in tests, or a local mirror of EDGAR.

Adapted from graphrag-benchmark `services/edgar/protocols.py`.
"""

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class DocumentFetcher(Protocol):
    """Fetches EDGAR URLs. `immutable` tells a caching fetcher whether the content can change (an
    index, the ticker list) or not (a filed document); None lets it decide from the URL."""

    def get_bytes(self, url: str, immutable: bool | None = None) -> bytes: ...

    def get_json(self, url: str, immutable: bool | None = None) -> Any: ...
