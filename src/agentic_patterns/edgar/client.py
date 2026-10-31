"""The one HTTP client for SEC EDGAR.

Every EDGAR request in the process goes through `get_edgar_client()`, so the declared
User-Agent, the rate limit, retries and the fetch cache apply everywhere.

Adapted from graphrag-benchmark `services/edgar/client.py`.
"""

import json
import logging
import time
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

import requests

from agentic_patterns.config import settings
from agentic_patterns.edgar.cache import CachedResponse, FetchCache
from agentic_patterns.edgar.ratelimit import RateLimiter

logger = logging.getLogger(__name__)

_ARCHIVES_PATH = "/Archives/edgar/data/"
_RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})


class EdgarConfigError(RuntimeError):
    """EDGAR access is misconfigured (e.g. no User-Agent declared)."""


def is_immutable_url(url: str) -> bool:
    """Archive documents never change once accepted; indexes and APIs do."""
    return _ARCHIVES_PATH in url


class EdgarClient:
    """Rate-limited, retrying, caching GET for `sec.gov` and `data.sec.gov`."""

    def __init__(
        self,
        user_agent: str,
        rate_limiter: RateLimiter,
        cache_dir: Path,
        session: requests.Session | None = None,
        max_attempts: int = 5,
        timeout: float = 60.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not user_agent or not user_agent.strip():
            raise EdgarConfigError(
                "SEC EDGAR requires a declared User-Agent with a contact. Set EDGAR_USER_AGENT "
                "in .env, e.g. 'agentic-patterns-course jane.doe@example.com'."
            )
        self._session = session or requests.Session()
        self._session.headers.update({"User-Agent": user_agent})
        self._rate_limiter = rate_limiter
        self._cache = FetchCache(cache_dir)
        self._max_attempts = max_attempts
        self._timeout = timeout
        self._sleep = sleep

    def get(self, url: str, immutable: bool | None = None) -> CachedResponse:
        """Fetch `url`. `immutable` defaults to `is_immutable_url(url)`; when true a cache hit
        skips the network entirely."""
        if immutable is None:
            immutable = is_immutable_url(url)
        if immutable:
            cached = self._cache.get(url)
            if cached is not None:
                logger.debug("Cache hit: %s", url)
                return cached
        response = self._get_with_retry(url)
        content_type = response.headers.get("content-type", "application/octet-stream")
        return self._cache.put(url, response.content, content_type.split(";")[0])

    def get_bytes(self, url: str, immutable: bool | None = None) -> bytes:
        return self.get(url, immutable).content

    def get_json(self, url: str, immutable: bool | None = None) -> Any:
        return json.loads(self.get(url, immutable).content)

    def _get_with_retry(self, url: str) -> requests.Response:
        """GET with exponential backoff on 429, 5xx and transport errors.

        Non-retryable HTTP errors (404, 403, ...) raise `requests.HTTPError` immediately; the
        last retryable failure is re-raised after `max_attempts`.
        """
        for attempt in range(1, self._max_attempts + 1):
            self._rate_limiter.acquire()
            try:
                response = self._session.get(url, timeout=self._timeout)
            except (requests.ConnectionError, requests.Timeout) as exc:
                if attempt == self._max_attempts:
                    raise
                delay = self._backoff(attempt)
                logger.warning(
                    "%s on %s (attempt %d/%d); retrying in %.1fs",
                    type(exc).__name__, url, attempt, self._max_attempts, delay,
                )
                self._sleep(delay)
                continue

            if response.status_code in _RETRYABLE_STATUS and attempt < self._max_attempts:
                delay = self._retry_after(response) or self._backoff(attempt)
                logger.warning(
                    "HTTP %d on %s (attempt %d/%d); retrying in %.1fs",
                    response.status_code, url, attempt, self._max_attempts, delay,
                )
                self._sleep(delay)
                continue

            response.raise_for_status()
            return response
        raise AssertionError("unreachable")  # the loop always returns or raises

    @staticmethod
    def _backoff(attempt: int) -> float:
        return min(30.0, float(2 ** (attempt - 1)))

    @staticmethod
    def _retry_after(response: requests.Response) -> float | None:
        value = response.headers.get("Retry-After")
        if value is None:
            return None
        try:
            return min(60.0, max(0.0, float(value)))
        except ValueError:
            return None  # HTTP-date form; fall back to exponential backoff


@lru_cache(maxsize=1)
def get_edgar_client() -> EdgarClient:
    """The process-wide client (one rate limiter shared by every caller).

    Built lazily so importing this module never fails; raises `EdgarConfigError` on first use
    if `EDGAR_USER_AGENT` is unset. The fetch cache lives in `<DATA_DIR>/edgar_cache`.
    """
    return EdgarClient(
        user_agent=settings.edgar_user_agent,
        rate_limiter=RateLimiter(settings.edgar_requests_per_second),
        cache_dir=settings.data_dir / "edgar_cache",
    )
