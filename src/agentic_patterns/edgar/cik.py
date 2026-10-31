"""Company name or ticker -> CIK resolution.

The order is:

1. `KNOWN_CIKS`: an explicit, verified override map covering the course companies (ADR-0003),
   by name and by ticker. No network.
2. A ticker, when the input is one ("AMD").
3. An exact normalised-name match in `company_tickers_exchange.json`.
4. Fuzzy word-overlap scoring over the same file.

Adapted from graphrag-benchmark `services/edgar/cik.py`; its last step, EDGAR's HTML company
search for delisted companies, is left out.
"""

import logging
import re
import string
import threading
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from agentic_patterns.edgar.client import get_edgar_client
from agentic_patterns.edgar.protocols import DocumentFetcher
from agentic_patterns.edgar.submissions import normalize_cik

logger = logging.getLogger(__name__)

COMPANY_TICKERS_URL = "https://www.sec.gov/files/company_tickers_exchange.json"

_COMPANY_STOP_WORDS = frozenset({
    "inc", "corp", "corporation", "co", "ltd", "llc", "plc", "company",
    "the", "and", "of", "group", "holdings",
})

# The course companies (ADR-0003). Keys are normalised with `name_key`; add aliases rather than
# loosening matching. Checked against data.sec.gov/submissions by tests/e2e/test_edgar_e2e.py.
KNOWN_CIKS: dict[str, str] = {
    "walmart": "104169", "wmt": "104169",
    "home depot": "354950", "hd": "354950",
    "tesla": "1318605", "tsla": "1318605",
    "microsoft": "789019", "msft": "789019",
    "nvidia": "1045810", "nvda": "1045810",
}


# ---------------------------------------------------------------------------
# Name matching
# ---------------------------------------------------------------------------


def normalize_name_words(text: str) -> set[str]:
    """Split text into lowercase words, stripping leading/trailing punctuation from each."""
    words = (w.strip(string.punctuation) for w in text.lower().split())
    return {w for w in words if w}


def name_key(name: str) -> str:
    """Order-preserving normalised name: 'Coca-Cola Co.' -> 'coca cola'."""
    words = re.sub(r"[^0-9a-z]+", " ", name.lower()).split()
    return " ".join(w for w in words if w not in _COMPANY_STOP_WORDS)


def score_name_match(entity_name: str, query_words: set[str]) -> float:
    """Precision-weighted overlap with punctuation-normalised comparison."""
    entity_words = normalize_name_words(entity_name)
    norm_query = {w.strip(string.punctuation) for w in query_words if w.strip(string.punctuation)}
    if not entity_words or not norm_query:
        return 0.0
    q_matched = sum(1 for w in norm_query if w in entity_words)
    e_matched = sum(1 for w in entity_words if w in norm_query)
    return q_matched + e_matched / len(entity_words)


# ---------------------------------------------------------------------------
# Resolver
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CikMatch:
    cik: str
    name: str
    method: str  # "override" | "ticker" | "exact" | "fuzzy"


class CikResolver:
    def __init__(self, client: DocumentFetcher, overrides: dict[str, str] | None = None) -> None:
        self._client = client
        source = overrides if overrides is not None else KNOWN_CIKS
        self._overrides = {name_key(k): normalize_cik(v) for k, v in source.items()}
        self._rows: list[tuple[str, str, str]] | None = None  # (cik, name, ticker)
        self._lock = threading.Lock()

    def resolve(self, company_name: str) -> CikMatch:
        """The CIK for a company name or ticker. Raises `ValueError` when nothing matches."""
        key = name_key(company_name)
        if key in self._overrides:
            return self._log(company_name, CikMatch(self._overrides[key], company_name, "override"))

        rows = self._ticker_rows()
        stripped = company_name.strip()
        if stripped.isupper() and " " not in stripped:
            for cik, name, ticker in rows:
                if ticker.upper() == stripped:
                    return self._log(company_name, CikMatch(cik, name, "ticker"))

        exact = {(cik, name) for cik, name, _ in rows if name_key(name) == key}
        if len({cik for cik, _ in exact}) == 1:
            cik, name = next(iter(exact))
            return self._log(company_name, CikMatch(cik, name, "exact"))

        # Legal suffixes are excluded: "XYZ Corp" must not score against "NVIDIA CORP".
        query_words = normalize_name_words(company_name) - _COMPANY_STOP_WORDS
        best_cik, best_name, best_score = "", "", 0.0
        for cik, name, _ in rows:
            score = score_name_match(name, query_words)
            if score > best_score:
                best_cik, best_name, best_score = cik, name, score
        if best_cik and best_score >= 1.5:
            match = CikMatch(best_cik, best_name, "fuzzy")
            return self._log(company_name, match, f"score={best_score:.2f}")

        raise ValueError(
            f"No EDGAR company matches '{company_name}' (best candidate: '{best_name}', "
            f"score {best_score:.2f}). Use the SEC-registered name or the ticker."
        )

    @staticmethod
    def _log(company_name: str, match: CikMatch, extra: str = "") -> CikMatch:
        logger.info(
            "'%s' -> CIK=%s '%s' via %s%s",
            company_name, match.cik, match.name, match.method, f" ({extra})" if extra else "",
        )
        return match

    def _ticker_rows(self) -> list[tuple[str, str, str]]:
        """`company_tickers_exchange.json` as (cik, name, ticker), loaded once per resolver."""
        with self._lock:
            if self._rows is None:
                data: dict[str, Any] = self._client.get_json(COMPANY_TICKERS_URL, immutable=False)
                fields = data.get("fields", [])
                cik_i = fields.index("cik") if "cik" in fields else 0
                name_i = fields.index("name") if "name" in fields else 1
                ticker_i = fields.index("ticker") if "ticker" in fields else 2
                self._rows = [
                    (normalize_cik(row[cik_i]), str(row[name_i]), str(row[ticker_i] or ""))
                    for row in data.get("data", [])
                ]
                logger.info("Loaded company tickers (%d entries)", len(self._rows))
            return self._rows


@lru_cache(maxsize=1)
def get_cik_resolver() -> CikResolver:
    """Process-wide resolver (the ticker file is downloaded once)."""
    return CikResolver(get_edgar_client())
