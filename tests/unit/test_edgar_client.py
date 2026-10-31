"""Unit tests for the EDGAR HTTP layer (edgar/client, cache, ratelimit).

Adapted from graphrag-benchmark `tests/test_edgar_client.py`.
"""

import json

import pytest
import requests

from agentic_patterns.edgar import companyfacts
from agentic_patterns.edgar.client import EdgarClient, EdgarConfigError, is_immutable_url
from agentic_patterns.edgar.protocols import DocumentFetcher
from agentic_patterns.edgar.ratelimit import RateLimiter
from tests.unit.edgar_fakes import make_client

ARCHIVE_URL = (
    "https://www.sec.gov/Archives/edgar/data/104169/000010416918000028/wmtform10-kx1312018.htm"
)
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK0000104169.json"


class TestUserAgent:
    @pytest.mark.parametrize("ua", ["", "   "])
    def test_missing_user_agent_is_a_config_error(self, ua, tmp_path):
        with pytest.raises(EdgarConfigError, match="EDGAR_USER_AGENT"):
            EdgarClient(user_agent=ua, rate_limiter=RateLimiter(10), cache_dir=tmp_path)

    def test_user_agent_is_sent_on_the_session(self, tmp_path):
        _, session = make_client({}, tmp_path)
        assert session.headers["User-Agent"] == "agentic-patterns-tests test@example.com"


class TestRateLimiter:
    def test_spaces_calls_evenly(self):
        now = [100.0]
        sleeps = []

        def sleep(s):
            sleeps.append(s)
            now[0] += s

        limiter = RateLimiter(10, clock=lambda: now[0], sleep=sleep)
        for _ in range(4):
            limiter.acquire()
        assert sleeps == pytest.approx([0.1, 0.1, 0.1])

    def test_no_wait_after_idle_period(self):
        now = [0.0]
        sleeps = []
        limiter = RateLimiter(10, clock=lambda: now[0], sleep=sleeps.append)
        limiter.acquire()
        now[0] += 5.0
        limiter.acquire()
        assert sleeps == []

    def test_rate_must_be_positive(self):
        with pytest.raises(ValueError):
            RateLimiter(0)


class TestRetry:
    def test_retries_429_then_succeeds(self, tmp_path):
        client, session = make_client(
            {SUBMISSIONS_URL: [429, 503, {"name": "WALMART"}]}, tmp_path
        )
        assert client.get_json(SUBMISSIONS_URL) == {"name": "WALMART"}
        assert len(session.calls) == 3

    def test_retries_transport_errors(self, tmp_path):
        replies = [requests.ConnectionError("reset"), requests.Timeout("slow"), {"ok": 1}]
        client, session = make_client({SUBMISSIONS_URL: replies}, tmp_path)
        assert client.get_json(SUBMISSIONS_URL) == {"ok": 1}
        assert len(session.calls) == 3

    def test_honours_retry_after(self, tmp_path):
        sleeps = []
        client, _ = make_client(
            {SUBMISSIONS_URL: [(429, b"", {"Retry-After": "7"}), {"ok": 1}]}, tmp_path
        )
        client._sleep = sleeps.append
        client.get_json(SUBMISSIONS_URL)
        assert sleeps == [7.0]

    def test_gives_up_after_max_attempts(self, tmp_path):
        client, session = make_client({SUBMISSIONS_URL: [503]}, tmp_path, max_attempts=3)
        with pytest.raises(requests.HTTPError):
            client.get(SUBMISSIONS_URL)
        assert len(session.calls) == 3

    def test_does_not_retry_404(self, tmp_path):
        client, session = make_client({}, tmp_path)
        with pytest.raises(requests.HTTPError):
            client.get(SUBMISSIONS_URL)
        assert len(session.calls) == 1


class TestCache:
    def test_archive_urls_are_immutable(self):
        assert is_immutable_url(ARCHIVE_URL)
        assert not is_immutable_url(SUBMISSIONS_URL)
        assert not is_immutable_url(
            "https://data.sec.gov/api/xbrl/companyfacts/CIK0000104169.json"
        )

    def test_archive_hit_skips_network(self, tmp_path):
        client, session = make_client({ARCHIVE_URL: b"<html>10-K</html>"}, tmp_path)
        assert client.get_bytes(ARCHIVE_URL) == b"<html>10-K</html>"
        assert client.get_bytes(ARCHIVE_URL) == b"<html>10-K</html>"
        assert session.calls == [ARCHIVE_URL]

    def test_cache_survives_a_new_client(self, tmp_path):
        client, _ = make_client({ARCHIVE_URL: b"<html>10-K</html>"}, tmp_path)
        client.get(ARCHIVE_URL)
        fresh, session = make_client({}, tmp_path)
        cached = fresh.get(ARCHIVE_URL)
        assert cached.content == b"<html>10-K</html>"
        assert cached.content_type == "text/html"
        assert session.calls == []

    def test_mutable_urls_are_always_refetched(self, tmp_path):
        client, session = make_client({SUBMISSIONS_URL: [{"v": 1}, {"v": 2}]}, tmp_path)
        assert client.get_json(SUBMISSIONS_URL) == {"v": 1}
        assert client.get_json(SUBMISSIONS_URL) == {"v": 2}
        assert len(session.calls) == 2

    def test_failed_fetch_is_not_cached(self, tmp_path):
        client, _ = make_client({ARCHIVE_URL: [500]}, tmp_path, max_attempts=1)
        with pytest.raises(requests.HTTPError):
            client.get(ARCHIVE_URL)
        assert list(tmp_path.iterdir()) == []


def test_the_client_is_a_document_fetcher_and_any_fetcher_can_replace_it(tmp_path):
    """The edgar package reads EDGAR only through get_bytes and get_json (DocumentFetcher)."""
    client, _ = make_client({}, tmp_path)
    assert isinstance(client, DocumentFetcher)

    class Mirror:  # e.g. a local copy of EDGAR
        def __init__(self, pages):
            self.pages = pages

        def get_bytes(self, url, immutable=None):
            return self.pages[url]

        def get_json(self, url, immutable=None):
            return json.loads(self.pages[url])

    url = companyfacts.COMPANY_FACTS_URL.format(cik10="0000000042")
    payload = {"cik": 42, "entityName": "MIRRORED CO", "facts": {}}
    mirror = Mirror({url: json.dumps(payload).encode()})
    assert isinstance(mirror, DocumentFetcher) and not isinstance(object(), DocumentFetcher)
    assert companyfacts.load_company_facts(mirror, "42")["entityName"] == "MIRRORED CO"
