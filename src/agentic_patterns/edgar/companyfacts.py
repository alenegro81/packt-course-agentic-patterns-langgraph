"""XBRL company facts: financial figures as reported in a company's own 10-K filings.

EDGAR's company facts API (`/api/xbrl/companyfacts/CIK##########.json`) lists every value of
every concept once per filing that reported it: a fiscal year's capital expenditure appears in
that year's 10-K and again, as a comparative, in the next two. The value *as originally
reported* is the earliest-filed 10-K entry for that period. A later 10-K that reports a
different value for the same period is a restatement, and is shown as one.

Fiscal years are named as in ADR-0003 (`fiscal_year_of` of the period end).

Adapted from graphrag-benchmark `services/edgar/companyfacts.py`, without its point-in-time
`as_of` filter and in-memory cache: the course works on a fixed set of fiscal years.
"""

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

from agentic_patterns.edgar.protocols import DocumentFetcher
from agentic_patterns.edgar.submissions import fiscal_year_of, pad_cik

logger = logging.getLogger(__name__)

COMPANY_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik10}.json"
_ANNUAL_FORMS = {"10-K", "10-KT", "20-F"}
_MIN_ANNUAL_DAYS, _MAX_ANNUAL_DAYS = 350, 380
# A 10-K filed within this many days of the period end is that year's own report (later ones are
# comparatives; large filers file within 60-90 days, a 20-F within four months, late filers
# within about six).
_OWN_REPORT_MAX_DAYS = 200
_TAXONOMIES = ("us-gaap", "ifrs-full", "dei")


def load_company_facts(client: DocumentFetcher, cik: str | int) -> dict[str, Any]:
    """The company facts payload (always from the network: it changes with each filing)."""
    return client.get_json(COMPANY_FACTS_URL.format(cik10=pad_cik(cik)), immutable=False)


@dataclass(frozen=True)
class ConceptInfo:
    taxonomy: str
    name: str
    label: str
    description: str
    units: tuple[str, ...]
    annual_values: int  # how many fiscal years have a 10-K value


@dataclass(frozen=True)
class AnnualFact:
    taxonomy: str
    concept: str
    label: str
    unit: str
    fiscal_year: int
    start: date | None  # None for balance-sheet (instant) values
    end: date
    value: float
    accession_number: str
    form: str
    filed: date
    restated_value: float | None = None  # a later 10-K changed it
    restated_accession: str | None = None
    company_fiscal_year: int | None = None  # how the filer names this year (its DEI fiscal year)


def _parse_date(text: Any) -> date | None:
    try:
        return datetime.strptime(str(text)[:10], "%Y-%m-%d").date()
    except (TypeError, ValueError):
        return None


def _concept(facts: dict[str, Any], name: str) -> tuple[str, str, dict[str, Any]] | None:
    """(taxonomy, exact name, concept data) for `name`, optionally prefixed 'us-gaap:';
    case-insensitive."""
    taxonomy_hint, _, bare = name.rpartition(":")
    for taxonomy in [taxonomy_hint] if taxonomy_hint else _TAXONOMIES:
        concepts = facts.get("facts", {}).get(taxonomy, {})
        if bare in concepts:
            return taxonomy, bare, concepts[bare]
        lowered = {k.lower(): k for k in concepts}
        if bare.lower() in lowered:
            real = lowered[bare.lower()]
            return taxonomy, real, concepts[real]
    return None


def _annual_entries(entries: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """10-K entries for full fiscal years (or instants)."""
    out = []
    for e in entries:
        if e.get("form") not in _ANNUAL_FORMS:
            continue
        end, filed = _parse_date(e.get("end")), _parse_date(e.get("filed"))
        if end is None or filed is None:
            continue
        start = _parse_date(e.get("start"))
        if start is not None and not _MIN_ANNUAL_DAYS <= (end - start).days <= _MAX_ANNUAL_DAYS:
            continue  # a quarter or a stub period reported in the 10-K
        out.append({**e, "_start": start, "_end": end, "_filed": filed})
    return out


def annual_facts(
    facts: dict[str, Any], concept: str, fiscal_years: Sequence[int] = (), naming_offset: int = 0
) -> list[AnnualFact]:
    """The value of `concept` for each fiscal year, as originally reported in a 10-K, oldest
    first; all years with a value when `fiscal_years` is empty.

    Years are named by the calendar year they end in (`fiscal_year_of`); pass the company's
    `fiscal_year_naming_offset` to name them as the company does instead (Home Depot's year to
    2025-02-02 is then 2024, as in its 10-K). `fiscal_years` uses the same naming."""
    found = _concept(facts, concept)
    if found is None:
        return []
    taxonomy, name, data = found
    label = str(data.get("label") or name)
    out: list[AnnualFact] = []
    for unit, entries in (data.get("units") or {}).items():
        by_year: dict[int, list[dict[str, Any]]] = {}
        for e in _annual_entries(entries):
            by_year.setdefault(fiscal_year_of(e["_end"]) - naming_offset, []).append(e)
        for fy, rows in by_year.items():
            if fiscal_years and fy not in fiscal_years:
                continue
            # The period that belongs to this fiscal year's own report: latest end, then
            # earliest filing.
            latest_end = max(r["_end"] for r in rows)
            rows = sorted((r for r in rows if r["_end"] == latest_end), key=lambda r: r["_filed"])
            first, last = rows[0], rows[-1]
            restated = last.get("val") != first.get("val")
            # The filer's own name for the year, only from the year's own report: a comparative
            # column in a later 10-K carries that later report's fy (Microsoft's FY2016 revenue
            # under the ASC 606 concept was first filed in the FY2018 10-K, labelled "fiscal
            # 2018").
            own_report = (first["_filed"] - first["_end"]).days <= _OWN_REPORT_MAX_DAYS
            fy_text = str(first.get("fy") or "")
            out.append(AnnualFact(
                taxonomy=taxonomy, concept=name, label=label, unit=unit, fiscal_year=fy,
                start=first["_start"], end=first["_end"], value=first.get("val"),
                accession_number=str(first.get("accn") or ""), form=str(first.get("form")),
                filed=first["_filed"],
                restated_value=last.get("val") if restated else None,
                restated_accession=str(last.get("accn") or "") if restated else None,
                company_fiscal_year=int(fy_text) if fy_text.isdigit() and own_report else None,
            ))
    return sorted(out, key=lambda f: (f.unit, f.fiscal_year))


def fiscal_year_naming_offset(facts: dict[str, Any], recent: int = 5) -> int | None:
    """Our fiscal-year label minus the filer's own: 0 when the company names a year after the
    calendar year it ends in (Walmart's year to 2025-01-31 is its fiscal 2025), 1 when after the
    year it starts in (Home Depot's year to 2025-02-02 is its fiscal 2024). The majority over the
    latest `recent` 10-Ks; None when the facts do not say."""
    own: dict[str, tuple[date, int]] = {}
    for concepts in facts.get("facts", {}).values():
        for data in concepts.values():
            for entries in (data.get("units") or {}).values():
                for e in _annual_entries(entries):
                    fy_text = str(e.get("fy") or "")
                    if e["_start"] is None or e.get("fp") != "FY" or not fy_text.isdigit():
                        continue
                    current = own.get(e["accn"])
                    if current is None or e["_end"] > current[0]:
                        own[e["accn"]] = (e["_end"], int(fy_text))
    latest = sorted(own.values())[-recent:]
    if not latest:
        return None
    offsets = [fiscal_year_of(end) - fy for end, fy in latest]
    return max(set(offsets), key=offsets.count)


# Concepts that report the same line item. Companies change concept over time (Home Depot's
# revenue is SalesRevenueNet until FY2018, then RevenueFromContractWithCustomerExcludingAssessedTax)
# or use another one altogether (its capex is PaymentsToAcquireProductiveAssets). Definitions can
# differ (Revenues may include membership income that net sales exclude), so a substitute is
# always labelled with its concept. US GAAP names first, then IFRS (ifrs-full) names.
EQUIVALENT_CONCEPTS: tuple[tuple[str, ...], ...] = (
    ("RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet", "Revenues",
     "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueGoodsNet",
     "SalesRevenueServicesNet", "Revenue", "RevenueFromContractsWithCustomers"),
    ("CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold", "CostOfServices",
     "CostOfSales"),
    ("PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets",
     "PaymentsForCapitalImprovements",
     "PurchaseOfPropertyPlantAndEquipmentClassifiedAsInvestingActivities",
     "PurchaseOfPropertyPlantAndEquipment"),
    ("NetCashProvidedByUsedInOperatingActivities",
     "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
     "CashFlowsFromUsedInOperatingActivities"),
    ("NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic",
     "ProfitLossAttributableToOwnersOfParent"),
    ("ResearchAndDevelopmentExpense", "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost"),
    ("PaymentsForRepurchaseOfCommonStock", "PaymentsForRepurchaseOfEquity",
     "PaymentsToAcquireOrRedeemEntitysShares"),
    ("PaymentsOfDividendsCommonStock", "PaymentsOfDividends", "DividendsCommonStockCash",
     "DividendsPaidClassifiedAsFinancingActivities", "DividendsPaid"),
    ("ProceedsFromIssuanceOfLongTermDebt", "ProceedsFromIssuanceOfDebt",
     "ProceedsFromDebtNetOfIssuanceCosts", "ProceedsFromBorrowingsClassifiedAsFinancingActivities",
     "ProceedsFromNoncurrentBorrowings"),
    ("RepaymentsOfLongTermDebt", "RepaymentsOfDebt",
     "RepaymentsOfBorrowingsClassifiedAsFinancingActivities", "RepaymentsOfNoncurrentBorrowings"),
    ("PaymentsToAcquireBusinessesNetOfCashAcquired", "PaymentsToAcquireBusinessesGross",
     "CashFlowsUsedInObtainingControlOfSubsidiariesOrOtherBusinessesClassifiedAsInvestingActivities"),
    ("ProceedsFromIssuanceOfCommonStock", "ProceedsFromStockOptionsExercised",
     "ProceedsFromIssuingShares"),
    ("GrossProfit",),
    ("OperatingIncomeLoss", "ProfitLossFromOperatingActivities"),
)


def equivalent_concepts(concept: str) -> list[str]:
    """The other concepts that report the same line item as `concept` (without a taxonomy
    prefix)."""
    bare = concept.rpartition(":")[2].lower()
    for group in EQUIVALENT_CONCEPTS:
        if bare in (c.lower() for c in group):
            return [c for c in group if c.lower() != bare]
    return []


# Analyst names of common line items -> the preferred concept of their EQUIVALENT_CONCEPTS group
_REVENUE = "RevenueFromContractWithCustomerExcludingAssessedTax"
_CAPEX = "PaymentsToAcquirePropertyPlantAndEquipment"
METRIC_CONCEPTS: dict[str, str] = {
    "revenue": _REVENUE, "revenues": _REVENUE, "sales": _REVENUE, "net sales": _REVENUE,
    "total revenue": _REVENUE,
    "cost of revenue": "CostOfRevenue", "cost of sales": "CostOfRevenue",
    "gross profit": "GrossProfit",
    "operating income": "OperatingIncomeLoss",
    "net income": "NetIncomeLoss", "earnings": "NetIncomeLoss", "profit": "NetIncomeLoss",
    "operating cash flow": "NetCashProvidedByUsedInOperatingActivities",
    "cash from operations": "NetCashProvidedByUsedInOperatingActivities",
    "capex": _CAPEX, "capital expenditure": _CAPEX, "capital expenditures": _CAPEX,
    "capital spending": _CAPEX,
    "r&d": "ResearchAndDevelopmentExpense",
    "research and development": "ResearchAndDevelopmentExpense",
    "buybacks": "PaymentsForRepurchaseOfCommonStock",
    "share repurchases": "PaymentsForRepurchaseOfCommonStock",
    "dividends": "PaymentsOfDividendsCommonStock",
    "dividends paid": "PaymentsOfDividendsCommonStock",
}


def metric_concepts(metric: str) -> list[str]:
    """The concepts that report `metric` when it is a common line item ("capex", "Net income"),
    preferred first; [] for anything else."""
    head = METRIC_CONCEPTS.get(" ".join(metric.lower().split()))
    return [head, *equivalent_concepts(head)] if head else []


def annual_facts_with_equivalents(
    facts: dict[str, Any], concept: str, fiscal_years: Sequence[int] = (), naming_offset: int = 0
) -> list[AnnualFact]:
    """`annual_facts` for `concept`, completed year by year from its equivalents (in order) when
    it has no value; each AnnualFact keeps the concept it was actually reported under."""
    found = annual_facts(facts, concept, fiscal_years, naming_offset)
    covered = {f.fiscal_year for f in found}
    for other in equivalent_concepts(concept):
        extra = [
            f for f in annual_facts(facts, other, fiscal_years, naming_offset)
            if f.fiscal_year not in covered
        ]
        found += extra
        covered |= {f.fiscal_year for f in extra}
        if fiscal_years and covered >= set(fiscal_years):
            break
    return sorted(found, key=lambda f: (f.unit, f.fiscal_year))


# Analyst wording -> the words XBRL concept names and labels use
_SYNONYMS = {
    "capex": "payments acquire purchase property plant equipment",
    "capital expenditure": "payments acquire purchase property plant equipment",
    "capital expenditures": "payments acquire purchase property plant equipment",
    "buyback": "payments repurchase common stock",
    "buybacks": "payments repurchase common stock",
    "share repurchases": "payments repurchase common stock",
    "revenue": "revenues revenue contract customer",
    "sales": "revenues revenue contract customer",
    "operating cash flow": "net cash provided operating activities",
    "r&d": "research development expense",
    "acquisitions": "payments acquire businesses net cash acquired",
    "debt repayment": "repayments debt",
    "net income": "net income loss",
    "earnings": "net income loss",
}
_STOP_WORDS = {"the", "and", "for", "from", "with", "total", "of", "per"}


def _words(text: str) -> set[str]:
    """Lower-case words, plural 's' stripped, stop words removed."""
    out = set()
    for w in re.findall(r"[a-z&]+", text.lower()):
        if len(w) <= 2 or w in _STOP_WORDS:
            continue
        out.add(w[:-1] if w.endswith("s") and len(w) > 4 else w)
    return out


def expand_concept_query(query: str) -> str:
    """`query` plus the XBRL wording of the analyst terms it contains ("capex" -> "payments
    acquire purchase property plant equipment")."""
    lowered = query.lower()
    extra = [v for k, v in _SYNONYMS.items() if re.search(rf"\b{re.escape(k)}\b", lowered)]
    return " ".join([query, *extra])


def search_concepts(facts: dict[str, Any], query: str, top_k: int = 15) -> list[ConceptInfo]:
    """Concepts ranked by the share of the query's words (after synonyms such as capex ->
    'payments to acquire property, plant and equipment') found in their name or label, with a
    small weight for the description; concepts with annual 10-K values rank first on ties."""
    words = _words(expand_concept_query(query))
    if not words:
        return []
    scored: list[tuple[float, ConceptInfo]] = []
    for taxonomy in _TAXONOMIES:
        for name, data in facts.get("facts", {}).get(taxonomy, {}).items():
            label = str(data.get("label") or "")
            description = str(data.get("description") or "")
            title_words = _words(re.sub(r"([A-Z])", r" \1", name)) | _words(label)
            matched = words & title_words
            if not matched:
                continue
            coverage = len(matched) / len(words)
            precision = len(matched) / max(len(title_words), 1)
            score = 3 * coverage + precision + 0.2 * len(words & _words(description))
            units = data.get("units") or {}
            years = {
                fiscal_year_of(e["_end"])
                for entries in units.values()
                for e in _annual_entries(entries)
            }
            if years:
                score += 0.5
            info = ConceptInfo(taxonomy, name, label, description, tuple(units), len(years))
            scored.append((score, info))
    scored.sort(key=lambda s: (-s[0], -s[1].annual_values, s[1].name))
    logger.info("search '%s': %d candidate concept(s)", query, len(scored))
    return [c for _, c in scored[:top_k]]
