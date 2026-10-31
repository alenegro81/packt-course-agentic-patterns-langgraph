"""Offline stand-ins for EDGAR HTTP, backed by fixtures recorded from the live API
(`tests/unit/fixtures/edgar/`, trimmed to the rows the tests need).

Adapted from graphrag-benchmark `tests/edgar_fakes.py`.
"""

import json
from pathlib import Path

import requests

from agentic_patterns.edgar.client import EdgarClient
from agentic_patterns.edgar.ratelimit import RateLimiter

FIXTURES = Path(__file__).parent / "fixtures" / "edgar"

Reply = bytes | dict | int | Exception | tuple[int, bytes, dict[str, str]]


def fixture_json(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text())


def submissions_routes(fixture_prefix: str) -> dict[str, Reply]:
    """URL -> payload for a recorded submissions index and its older pages."""
    payload = fixture_json(f"{fixture_prefix}_submissions.json")
    cik10 = str(payload["cik"]).zfill(10)
    routes: dict[str, Reply] = {f"https://data.sec.gov/submissions/CIK{cik10}.json": payload}
    for i, page in enumerate(payload["filings"].get("files", []), start=1):
        url = f"https://data.sec.gov/submissions/{page['name']}"
        routes[url] = fixture_json(f"{fixture_prefix}_page_{i:03d}.json")
    return routes


def _response(
    url: str, status: int, content: bytes, headers: dict[str, str] | None = None
) -> requests.Response:
    r = requests.Response()
    r.status_code = status
    r._content = content
    r.url = url
    r.headers.update(headers or {})
    return r


class FakeSession:
    """Maps URL -> reply. A list of replies is consumed in order (for retries).

    A reply is a dict (JSON body), bytes, a status code, an exception to raise, or a
    `(status, body, headers)` tuple.
    """

    def __init__(self, routes: dict[str, Reply | list[Reply]]) -> None:
        self.routes = dict(routes)
        self.headers: dict[str, str] = {}
        self.calls: list[str] = []
        # Reply for unrouted URLs; None means 404.
        self.default: Reply | None = None

    def get(self, url: str, timeout: float = 0) -> requests.Response:
        self.calls.append(url)
        if url not in self.routes and self.default is None:
            return _response(url, 404, b"not found")
        reply = self.routes.get(url, self.default)
        if isinstance(reply, list):
            reply = reply.pop(0) if len(reply) > 1 else reply[0]
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, int):
            return _response(url, reply, b"")
        if isinstance(reply, tuple):
            return _response(url, *reply)
        if isinstance(reply, dict):
            body = json.dumps(reply).encode()
            return _response(url, 200, body, {"content-type": "application/json"})
        return _response(url, 200, reply, {"content-type": "text/html"})


def make_client(
    routes: dict[str, Reply | list[Reply]], cache_dir: Path, **kwargs
) -> tuple[EdgarClient, FakeSession]:
    session = FakeSession(routes)
    client = EdgarClient(
        user_agent="agentic-patterns-tests test@example.com",
        rate_limiter=RateLimiter(1_000_000),
        cache_dir=cache_dir,
        session=session,  # type: ignore[arg-type]
        sleep=lambda _s: None,
        **kwargs,
    )
    return client, session
