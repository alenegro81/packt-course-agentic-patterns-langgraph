"""SEC EDGAR sourcing (Module 0): one client (User-Agent, rate limit, retry, cache) plus CIK
resolution, the filing index with fiscal-calendar selection, XBRL company facts and an HTML
helper, all built on it.

Adapted from graphrag-benchmark `services/edgar/` (its design: graphrag-benchmark
`docs/adr/0002-edgar-sourcing-layer.md`; here: docs/adr/0001 and 0003).
"""

from agentic_patterns.edgar.cik import KNOWN_CIKS, CikMatch, CikResolver, get_cik_resolver
from agentic_patterns.edgar.client import (
    EdgarClient,
    EdgarConfigError,
    get_edgar_client,
    is_immutable_url,
)
from agentic_patterns.edgar.companyfacts import (
    AnnualFact,
    ConceptInfo,
    annual_facts,
    annual_facts_with_equivalents,
    equivalent_concepts,
    expand_concept_query,
    fiscal_year_naming_offset,
    load_company_facts,
    metric_concepts,
    search_concepts,
)
from agentic_patterns.edgar.html import strip_hidden_ixbrl
from agentic_patterns.edgar.protocols import DocumentFetcher
from agentic_patterns.edgar.submissions import (
    CompanySubmissions,
    Filing,
    FilingNotFoundError,
    FilingPeriod,
    find_filing,
    fiscal_year_of,
    load_submissions,
    normalize_cik,
    pad_cik,
    parse_period,
)

__all__ = [
    "KNOWN_CIKS", "AnnualFact", "CikMatch", "CikResolver", "CompanySubmissions", "ConceptInfo",
    "DocumentFetcher", "EdgarClient", "EdgarConfigError", "Filing", "FilingNotFoundError",
    "FilingPeriod", "annual_facts", "annual_facts_with_equivalents", "equivalent_concepts",
    "expand_concept_query", "find_filing", "fiscal_year_naming_offset", "fiscal_year_of",
    "get_cik_resolver", "get_edgar_client", "is_immutable_url", "load_company_facts",
    "load_submissions", "metric_concepts", "normalize_cik", "pad_cik", "parse_period", "search_concepts", "strip_hidden_ixbrl",
]
