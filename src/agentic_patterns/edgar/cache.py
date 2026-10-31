"""URL-keyed fetch cache for EDGAR responses.

EDGAR sends no `ETag` or `Last-Modified` headers, so conditional GETs are not possible. Instead
the client decides per URL whether a response can be reused:

* Archive documents (`/Archives/edgar/data/...`) are immutable: a corrected filing gets a new
  accession number, never a rewritten URL. A cache hit skips the network.
* Everything else (the submissions index, `company_tickers*.json`, XBRL `companyfacts`) changes
  over time and is always refetched. It is still written here so the last good copy can be
  inspected offline.

Layout: `<root>/<sha256(url)>.blob` plus a `.json` sidecar with the URL, content type and fetch
time.

Adapted from graphrag-benchmark `services/edgar/cache.py`.
"""

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path


@dataclass(frozen=True)
class CachedResponse:
    url: str
    content: bytes
    content_type: str
    fetched_at: datetime


def _url_key(url: str) -> str:
    return hashlib.sha256(url.encode("utf-8")).hexdigest()


class FetchCache:
    def __init__(self, root: Path) -> None:
        self._root = root

    def get(self, url: str) -> CachedResponse | None:
        key = _url_key(url)
        meta_path = self._root / f"{key}.json"
        blob_path = self._root / f"{key}.blob"
        if not meta_path.exists() or not blob_path.exists():
            return None
        meta = json.loads(meta_path.read_text())
        return CachedResponse(
            url=url,
            content=blob_path.read_bytes(),
            content_type=meta.get("content_type", "application/octet-stream"),
            fetched_at=datetime.fromisoformat(meta["fetched_at"]),
        )

    def put(self, url: str, content: bytes, content_type: str) -> CachedResponse:
        self._root.mkdir(parents=True, exist_ok=True)
        key = _url_key(url)
        fetched_at = datetime.now(UTC)
        # Blob first: a sidecar without its blob reads as a miss, never as a hit.
        (self._root / f"{key}.blob").write_bytes(content)
        meta = {"url": url, "content_type": content_type, "fetched_at": fetched_at.isoformat()}
        (self._root / f"{key}.json").write_text(json.dumps(meta))
        return CachedResponse(
            url=url, content=content, content_type=content_type, fetched_at=fetched_at
        )
