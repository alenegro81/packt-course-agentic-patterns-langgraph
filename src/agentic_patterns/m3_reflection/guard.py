"""The numeric guard: a deterministic check acting as a reviewer (SOURCE_MAP [S3.5]).

Every figure in an answer must match, at the precision it is written with, a value from the
evidence the answer cites: a reported figure, a number in a cited passage, or the ratio, percent
change, sum or difference of two cited reported figures (the course agent has no compute tool,
so the answer may do simple arithmetic and the guard redoes it). Every cited reference must
exist. A failure is returned as a `problem` string, never raised, naming each failing figure and
the closest value the evidence supports ("3.8x (closest supported: 4.8x = NVDA FY2025 Revenues /
NVDA FY2023 Revenues)"): the graph turns it into one bounded answer retry with that exact
feedback. Saying what is wrong is not enough; the first live retry without the closest value
replaced "3.8x" with "3.84x".

The arithmetic is specific to financial figures; the transferable idea is the shape: a check in
Python that names what is wrong, and a graph that retries once with that name.

Years, dates, fiscal-year labels, references in square brackets, small counts (up to 12) and
numbers already in the question are not figures. Numbers written in words ("six times") and
figures derived from more than two values are not checked.

Simplified from graphrag-benchmark `agent/sharadar_analyst/sharadar_analyst_evidence.py`
(`number_tokens`, `unverified_numbers`) and `sharadar_analyst_nodes.py` (`check_draft`), and MIR
`agents/interrogation/synthesis.py` (`_validate_draft`): floats instead of `Decimal`, no
percentage points; derived figures added.
"""

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import permutations
from typing import Literal

from agentic_patterns.common.questions import Status
from agentic_patterns.common.retrieval import ReportedFact
from agentic_patterns.common.tools import Evidence

Kind = Literal["amount", "percent", "times"]

_REF = re.compile(r"\[([^\[\]]+)\]")
_MONTH = (r"(?:January|February|March|April|May|June|July|August|September|October|November"
          r"|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.?")
_NOT_FIGURES = [
    _REF,
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),  # ISO dates
    re.compile(r"\bFY\s*'?\d{2,4}\b", re.IGNORECASE),  # FY2025, FY'25
    re.compile(rf"\b{_MONTH}\s+\d{{1,2}}\b", re.IGNORECASE),  # January 31
    re.compile(r"\b\d{1,2}\s+" + _MONTH, re.IGNORECASE),  # 31 January
    re.compile(r"\bItem\s+\d+[A-C]?\b", re.IGNORECASE),  # Item 1A
]
_SCALES = {
    "thousand": 1e3, "k": 1e3,
    "million": 1e6, "mn": 1e6, "m": 1e6,
    "billion": 1e9, "bn": 1e9, "b": 1e9,
    "trillion": 1e12, "tn": 1e12,
}
_NUMBER = re.compile(
    r"(?<![\w.])(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?:\s*(?P<suffix>%|percent\b|x\b|times\b|thousand\b|million\b|billion\b|trillion\b"
    r"|mn\b|bn\b|tn\b|[kmb]\b))?",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Figure:
    """A number as written: '$130.5 billion' is value 130.5, 1 place, scale 1e9."""

    text: str
    value: float
    places: int
    scale: float
    kind: Kind
    suffix: str = ""

    def write(self, value: float) -> str:
        """`value` written as this figure is: same scale, places and suffix."""
        space = " " if len(self.suffix) > 1 and self.suffix != "percent" else ""
        return f"{abs(value) / self.scale:,.{self.places}f}{space}{self.suffix}"


def figures(text: str) -> list[Figure]:
    """The figures written in `text`; years, dates and references removed first."""
    for pattern in _NOT_FIGURES:
        text = pattern.sub(" ", text)
    found = []
    for m in _NUMBER.finditer(text):
        raw = m.group("num").replace(",", "")
        suffix = (m.group("suffix") or "").lower()
        places = len(raw.split(".")[1]) if "." in raw else 0
        value = float(raw)
        if not suffix and places == 0 and "," not in m.group("num") and 1900 <= value <= 2100:
            continue  # a year
        kind: Kind = ("percent" if suffix in ("%", "percent")
                      else "times" if suffix in ("x", "times") else "amount")
        found.append(Figure(m.group(0).strip(), value, places, _SCALES.get(suffix, 1.0), kind,
                            m.group("suffix") or ""))
    return found


def evidence_values(
    cited: Sequence[Evidence], *, derived: bool = True
) -> dict[Kind, dict[float, str]]:
    """What a figure may match, by kind, each value with where it comes from: the cited reported
    figures and the numbers in the cited passages, plus (with `derived`) the ratio, percent
    change, sum and difference of every pair of cited reported figures in the same unit."""
    values: dict[Kind, dict[float, str]] = {"amount": {}, "percent": {}, "times": {}}
    facts = [item for item in cited if isinstance(item, ReportedFact)] if derived else []
    for item in cited:
        if isinstance(item, ReportedFact):
            values["amount"].setdefault(item.value, item.ref)
        else:
            for f in figures(item.text):
                values[f.kind].setdefault(f.value * f.scale, item.ref)
    for a, b in permutations(facts, 2):
        if a.unit != b.unit or not a.value:
            continue
        ratio = b.value / a.value
        values["times"].setdefault(ratio, f"{b.ref} / {a.ref}")
        values["percent"].setdefault(ratio * 100, f"{b.ref} as a percentage of {a.ref}")
        values["percent"].setdefault((ratio - 1) * 100, f"the change from {a.ref} to {b.ref}")
        values["amount"].setdefault(a.value + b.value, f"{a.ref} + {b.ref}")
        values["amount"].setdefault(b.value - a.value, f"{b.ref} - {a.ref}")
    return values


def matches(figure: Figure, value: float) -> bool:
    """`figure` is `value` at the figure's scale, rounded to the places written; sign ignored."""
    tolerance = 0.5 * 10 ** -figure.places + 1e-9
    return abs(abs(value) / figure.scale - figure.value) <= tolerance


def closest(figure: Figure, values: dict[float, str]) -> str:
    """The supported value nearest to `figure`, written as the figure is, and its source; empty
    when even the nearest is more than twice or less than half the figure: that is not a slip,
    and naming it would invite the model to swap in an unrelated number."""
    if not values or not figure.value:
        return ""
    value = min(values, key=lambda v: abs(abs(v) / figure.scale - figure.value))
    if not 0.5 <= abs(value) / figure.scale / figure.value <= 2:
        return ""
    return f"{figure.write(value)} = {values[value]}"


def unverified_figures(
    answer: str, cited: Sequence[Evidence], question: str = "", *, derived: bool = True
) -> dict[str, str]:
    """The figures in `answer` that match nothing in the `cited` evidence, each with the closest
    value the evidence supports (empty: verified). `derived=False` accepts only the values the
    evidence states (Module 4's fact extraction)."""
    allowed = {f.value * f.scale for f in figures(question)} | {f.value for f in figures(question)}
    values = evidence_values(cited, derived=derived)
    bad: dict[str, str] = {}
    for f in figures(answer):
        if f.value * f.scale in allowed or f.value in allowed:
            continue
        if f.kind == "amount" and f.places == 0 and f.scale == 1 and f.value <= 12:
            continue  # a count: "3 years", "two of 5 companies"
        if not any(matches(f, v) for v in values[f.kind]):
            bad.setdefault(f.text, closest(f, values[f.kind]))
    return bad


def _norm(ref: str) -> str:
    return " ".join(ref.split()).lower()


def cited_refs(answer: str) -> list[str]:
    """The references in square brackets, in order, once each; '[a; b]' cites both."""
    refs = (part.strip() for block in _REF.findall(answer) for part in re.split(r"[;,]", block))
    return list(dict.fromkeys(ref for ref in refs if ref))


def resolve(refs: Iterable[str], evidence: Sequence[Evidence]) -> tuple[list[Evidence], list[str]]:
    """(the cited evidence, the references that match no evidence)."""
    by_ref = {_norm(item.ref): item for item in evidence}
    cited, unknown = [], []
    for ref in refs:
        item = by_ref.get(_norm(ref))
        if item is None:
            unknown.append(ref)
        elif item not in cited:
            cited.append(item)
    return cited, unknown


def check_draft(
    answer: str, status: Status, evidence: Sequence[Evidence], question: str = ""
) -> str | None:
    """The problem with a draft, or None. An insufficient draft states no figures to check."""
    if status == "insufficient_evidence":
        return None
    cited, unknown = resolve(cited_refs(answer), evidence)
    problems = []
    if unknown:
        problems.append(f"the references {unknown} match no retrieved evidence: cite references "
                        "exactly as the knowledge gives them")
    if not cited:
        problems.append("the answer cites no evidence: cite the reference of every figure")
    elif bad := unverified_figures(answer, cited, question):
        listed = "; ".join(f"{text} (closest supported: {hint})" if hint else text
                           for text, hint in bad.items())
        problems.append(f"these figures match no cited figure, nor the ratio, change, sum or "
                        f"difference of two cited figures: {listed}. Correct each one or remove "
                        "it, and cite the figures it comes from; do not mention the rejected "
                        "figures at all, not even to correct them")
    return "; ".join(problems) or None


def next_after_check(
    problem: str | None, status: Status, *, answers_left: int, retrievals_left: int
) -> Literal["answer", "review", "end"]:
    """Pure. A problem gets one answer retry while the budget lasts, then the run ends; an
    insufficient draft goes to the reviewer only if a retrieval retry could still change it."""
    if problem:
        return "answer" if answers_left > 0 else "end"
    if status == "insufficient_evidence" and retrievals_left <= 0:
        return "end"
    return "review"
