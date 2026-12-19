"""The course tool set: what the agents from Module 2 on can call.

Tool docstrings are the only tool prompt (SOURCE_MAP [S2.3]): `bind_tools` sends each docstring
to the model, and the grader's prompt is built from the same list (`tool_catalogue`). Strategy
prompts carry sequencing hints only, and each module binds exactly the tools its prompt names
(`MODULE_N_TOOLS` with `MODULE_N_STRATEGY_PROMPT`).

Every tool returns its result twice (`response_format="content_and_artifact"`): the text the
model reads, and a `ToolResult` the code keeps (the chunks and figures as objects). Tools never
raise for a model mistake: a company the course does not cover, a year outside the dataset or bad
Lucene syntax comes back as a note the model can act on.

Adapted from packt-course-beyond-graphrag `agent/tools.py` and `agent/prompts.py`, and
graphrag-benchmark `agent/retriever_tools.py` (`text_search_retrieval`, `section_retrieval`).
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from langchain_core.tools import BaseTool, tool
from neo4j.exceptions import ClientError

from agentic_patterns.common import retrieval
from agentic_patterns.common.retrieval import ReportedFact, RetrievedChunk
from agentic_patterns.dataset.companies import COMPANIES, FACT_YEARS, TEXT_YEARS, match_company

Evidence = RetrievedChunk | ReportedFact

MAX_K = 10  # results per search, whatever the model asks for
SECTION_PAGE = 6  # chunks per read_section call (about 2,700 tokens)

_COURSE = ", ".join(f"{c.name} ({c.ticker})" for c in COMPANIES)


@dataclass(frozen=True)
class ToolResult:
    """What a tool found (`items`) and what the model should know about it (`notes`)."""

    items: Sequence[Evidence] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def render(self) -> str:
        """The text the model reads: notes first, then one block per item, each with its
        [ref]."""
        return "\n\n".join([*self.notes, *map(render_item, self.items)]) or "No results."


def render_item(item: Evidence) -> str:
    if isinstance(item, ReportedFact):
        return f"[{item.ref}] {item.label}: {item.display_value()}, period ended {item.period_end}"
    return f"[{item.ref}] {item.section}\n{item.text}"


def _out(result: ToolResult) -> tuple[str, ToolResult]:
    return result.render(), result


# ---------------------------------------------------------------------------
# Argument checks: the model proposes, Python decides
# ---------------------------------------------------------------------------


def resolve_companies(names: Sequence[str] | None) -> tuple[list[str] | None, list[str]]:
    """The tickers of the course companies `names` refer to (None: no filter), and a note for
    each name that is not a course company."""
    if not names:
        return None, []
    tickers, notes = [], []
    for name in names:
        company = match_company(name)
        if company is None:
            notes.append(f"{name!r} is not a course company; the course covers {_COURSE}.")
        elif company.ticker not in tickers:
            tickers.append(company.ticker)
    return tickers, notes


def covered_years(
    years: Sequence[int] | None, covered: Sequence[int], what: str
) -> tuple[list[int] | None, list[str]]:
    """The requested years the dataset has `what` for (None: no filter), and a note naming the
    others."""
    if not years:
        return None, []
    inside = sorted({y for y in years if y in covered})
    outside = sorted({y for y in years if y not in covered})
    notes = []
    if outside:
        notes.append(
            f"No {what} for {', '.join(f'FY{y}' for y in outside)}: the course has {what} for "
            f"FY{min(covered)}-FY{max(covered)} only."
        )
    return inside, notes


def item_code(item: str) -> str:
    """'Item 1A.' -> '1A'."""
    return str(item).strip().upper().removeprefix("ITEM").strip(" .:")


def _clamp(k: int) -> int:
    return max(1, min(int(k), MAX_K))


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


def _search_text(
    search: Callable[..., list[RetrievedChunk]],
    query: str,
    companies: Sequence[str] | None,
    fiscal_years: Sequence[int] | None,
    k: int,
) -> tuple[str, ToolResult]:
    tickers, notes = resolve_companies(companies)
    years, year_notes = covered_years(fiscal_years, TEXT_YEARS, "10-K text")
    notes += year_notes
    if tickers == [] or years == []:  # every company or every year asked for is outside
        return _out(ToolResult(notes=notes))
    return _out(ToolResult(search(query, _clamp(k), tickers, years), notes))


@tool(response_format="content_and_artifact")
def semantic_search(
    query: str,
    companies: list[str] | None = None,
    fiscal_years: list[int] | None = None,
    k: int = 5,
) -> tuple[str, ToolResult]:
    """Search the text of the course companies' 10-K annual reports by meaning.

    Source: the 10-K filings of Walmart (WMT), Home Depot (HD), Tesla (TSLA), Microsoft (MSFT)
    and NVIDIA (NVDA), fiscal years 2023-2025 only, in passages of about 300 words. Fiscal years
    are named as each company names them. Best for what a company says: its business, strategy,
    risks, the reasons it gives for its results. Filter by `companies` and `fiscal_years`
    whenever the question names them: unfiltered, one company can fill every result. Not for
    reported figures (use find_concepts, then get_figures): numbers in the text may be rounded
    or about another period.

    Arguments: `query`, what to look for, without company names or years; `companies`, names or
    tickers; `fiscal_years`, e.g. [2024]; `k`, results wanted (at most 10).
    Every passage starts with its reference in square brackets: cite it as given.
    """
    return _search_text(retrieval.search_chunks, query, companies, fiscal_years, k)


@tool(response_format="content_and_artifact")
def fulltext_search(
    query: str,
    companies: list[str] | None = None,
    fiscal_years: list[int] | None = None,
    k: int = 5,
) -> tuple[str, ToolResult]:
    """Search the text of the course companies' 10-K annual reports for exact words (Lucene).

    Source: the same 10-K passages as semantic_search (WMT, HD, TSLA, MSFT, NVDA; fiscal years
    2023-2025 only). Best once you know the exact terms: a defined term, a product, a supplier's
    name, a line item. Lucene syntax: combine terms with AND / OR, quote phrases
    ("battery cells"), add ~ to a single word for fuzzy matching (supplier~); a fuzzy phrase
    ("battery cells"~) is not supported. Filter by `companies` and `fiscal_years` instead of
    writing them in the query. If several phrasings find nothing, the words are not in the
    text: use semantic_search instead.

    Arguments: `query`, a Lucene query; `companies`, names or tickers; `fiscal_years`,
    e.g. [2024]; `k`, results wanted (at most 10).
    Every passage starts with its reference in square brackets: cite it as given.
    """
    try:
        return _search_text(retrieval.fulltext_chunks, query, companies, fiscal_years, k)
    except ClientError as exc:
        reason = exc.message or str(exc)
        return _out(ToolResult(notes=[f"Invalid Lucene query {query!r}: {reason[:200]}"]))


@tool(response_format="content_and_artifact")
def read_section(
    company: str, fiscal_year: int, item: str, start: int = 0
) -> tuple[str, ToolResult]:
    """Read one Item of a company's 10-K in document order, a few passages at a time.

    Source: the same 10-K text as semantic_search (WMT, HD, TSLA, MSFT, NVDA; fiscal years
    2023-2025 only), split by the standard Form 10-K Items: 1 Business, 1A Risk Factors,
    1C Cybersecurity, 7 Management's Discussion and Analysis (MD&A), 7A Market Risk,
    8 Financial Statements, and the others. Use it when you need all of what an Item says
    rather than the passages most similar to a query, or to read on from a promising search
    hit (same company, year and Item). A note says when the Item continues and which `start`
    to pass next; an unknown Item gets the list of the filing's Items.

    Arguments: `company`, name or ticker; `fiscal_year`, e.g. 2024; `item`, e.g. "1A" or "7";
    `start`, the position to read from (0 for the beginning).
    Every passage starts with its reference in square brackets: cite it as given.
    """
    tickers, notes = resolve_companies([company])
    years, year_notes = covered_years([fiscal_year], TEXT_YEARS, "10-K text")
    if not tickers or not years:
        return _out(ToolResult(notes=notes + year_notes))
    ticker, code, start = tickers[0], item_code(item), max(0, int(start))
    chunks, total = retrieval.section_chunks(ticker, fiscal_year, code, start, SECTION_PAGE)
    label = f"{ticker} FY{fiscal_year} 10-K"
    if total == 0:
        items = "; ".join(
            f"{s['item']} {s['title']}" for s in retrieval.list_sections(ticker, fiscal_year)
        )
        return _out(ToolResult(notes=[f"{label} has no Item {code!r}. Its Items: {items}."]))
    if not chunks:
        notes = [f"Item {code} of the {label} has {total} passages: start must be below {total}."]
    elif start + len(chunks) < total:
        end = start + len(chunks)
        notes = [
            (
                f"Item {code} of the {label} has {total} passages; these are {start}-{end - 1}. "
                f"Call again with start={end} to read on."
            )
        ]
    return _out(ToolResult(chunks, notes))


@tool(response_format="content_and_artifact")
def find_concepts(company: str, metric: str) -> tuple[str, ToolResult]:
    """Find the XBRL concept names under which a company reports a figure.

    Source: the concepts each course company (WMT, HD, TSLA, MSFT, NVDA) used in its annual
    figures reported to the SEC, fiscal years 2016-2025. Companies report the same line item
    under different names (Walmart's capital expenditures are
    PaymentsToAcquirePropertyPlantAndEquipment, Home Depot's PaymentsToAcquireProductiveAssets),
    so call this before get_figures unless you already have the exact name. Returns up to five
    candidates, best first, with their labels.

    Arguments: `company`, name or ticker; `metric`, the figure in plain words, e.g.
    "net income", "capital expenditures", "research and development expense".
    """
    tickers, notes = resolve_companies([company])
    if not tickers:
        return _out(ToolResult(notes=notes))
    rows = retrieval.find_concepts(metric, tickers[0], limit=5)
    if not rows:
        note = (
            f"No concept found for {metric!r} in {tickers[0]}'s figures: try other words, e.g. "
            "the line item's name in the financial statements."
        )
        return _out(ToolResult(notes=[note]))
    listed = "; ".join(f"{r['concept']} ({r['label']})" for r in rows)
    note = f"Concepts {tickers[0]} reported for {metric!r}, best first: {listed}."
    return _out(ToolResult(notes=[note]))


@tool(response_format="content_and_artifact")
def get_figures(
    company: str, concepts: list[str], fiscal_years: list[int] | None = None
) -> tuple[str, ToolResult]:
    """Get the annual figures a company reported to the SEC, by XBRL concept and fiscal year.

    Source: the XBRL company facts of WMT, HD, TSLA, MSFT and NVDA from their 10-K filings,
    fiscal years 2016-2025, as originally reported; fiscal years as each company names them
    (Home Depot's year ended 2 February 2025 is FY2024). These are the reported numbers: prefer
    them to any figure found in the 10-K text. Get the concept names from find_concepts first.

    Arguments: `company`, name or ticker; `concepts`, exact concept names, e.g.
    ["NetIncomeLoss"]; `fiscal_years`, e.g. [2023, 2024, 2025] (omit for every year).
    Every figure starts with its reference in square brackets: cite it as given.
    """
    tickers, notes = resolve_companies([company])
    years, year_notes = covered_years(fiscal_years, FACT_YEARS, "reported figures")
    notes += year_notes
    if not tickers or years == []:
        return _out(ToolResult(notes=notes))
    facts = retrieval.get_facts(tickers[0], concepts, years)
    found = {f.concept for f in facts}
    if missing := [c for c in concepts if c not in found]:
        notes.append(
            f"No values for {', '.join(missing)} from {tickers[0]}"
            + (f" in {', '.join(f'FY{y}' for y in years)}" if years else "")
            + ": check the names with find_concepts."
        )
    return _out(ToolResult(facts, notes))


# ---------------------------------------------------------------------------
# Tool sets and their strategy prompts, always used in pairs
# ---------------------------------------------------------------------------

MODULE_2_TOOLS: list[BaseTool] = [
    semantic_search,
    fulltext_search,
    read_section,
    find_concepts,
    get_figures,
]

STRATEGY_PREAMBLE = """You are a financial research analyst. Use the tools available to you to \
answer the question: their descriptions say what each one covers and when to use it. Do not \
repeat a call you have already made (same tool, same arguments): change the query, the tool or \
the filters instead."""

MODULE_2_STRATEGY_HINT = """For a reported figure, call find_concepts, then get_figures with \
the concept names it returns. For what a company says (business, risks, the reasons for its \
results), use semantic_search; fulltext_search once you know the exact words; read_section to \
read a whole Item or read on from a hit. Filter by company and fiscal year whenever the question \
names them."""

MODULE_2_STRATEGY_PROMPT = STRATEGY_PREAMBLE + "\n\n" + MODULE_2_STRATEGY_HINT

# Module 4 runs the same tools: what changes is who decides which calls to make (a plan).
MODULE_4_TOOLS = MODULE_2_TOOLS
MODULE_4_STRATEGY_PROMPT = MODULE_2_STRATEGY_PROMPT


def tool_catalogue(tools: Sequence[BaseTool]) -> str:
    """The tools' names and docstrings, for a prompt that has no tools bound (a grader)."""
    return "\n\n".join(f"- {t.name}: {t.description}" for t in tools)
