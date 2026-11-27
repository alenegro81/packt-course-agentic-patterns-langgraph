"""The fixed question set every module runs: one question per kind of difficulty.

Expected answers come from the course dataset (fiscal years named as each company names them,
ADR-0005), so they do not drift. `expected` says what a correct answer contains, for a person or
a grader; `evidence` says where it is in the graph.
"""

from dataclasses import dataclass
from typing import Literal

Kind = Literal[
    "figure", "text", "multi_year", "comparison", "out_of_scope", "unanswerable", "dependent"
]
Status = Literal["answered", "partial", "insufficient_evidence", "out_of_scope"]


@dataclass(frozen=True)
class CourseQuestion:
    id: str
    kind: Kind
    question: str
    expected_status: Status
    expected: str
    evidence: str


QUESTIONS: tuple[CourseQuestion, ...] = (
    CourseQuestion(
        id="q1",
        kind="figure",
        question="What was Walmart's net income in fiscal 2025?",
        expected_status="answered",
        expected="$19,436 million (consolidated net income attributable to Walmart).",
        evidence="Fact WMT NetIncomeLoss FY2025 (year ended 2025-01-31)",
    ),
    CourseQuestion(
        id="q2",
        kind="text",
        question="What risks does Tesla see in its supply of battery cells?",
        expected_status="answered",
        expected=(
            "Dependence on a few qualified cell suppliers (Panasonic, CATL) with limited "
            "flexibility to change them; supply disruptions would limit vehicle and energy "
            "storage production; prices and availability of raw materials (lithium, nickel); the "
            "cost and uncertainty of manufacturing its own cells."
        ),
        evidence="TSLA FY2025 10-K, Item 1A Risk Factors",
    ),
    CourseQuestion(
        id="q3",
        kind="multi_year",
        question="How did NVIDIA's revenue change from fiscal 2023 to fiscal 2025?",
        expected_status="answered",
        expected=(
            "$26,974 million (FY2023) -> $60,922 million (FY2024) -> $130,497 million (FY2025): "
            "about 4.8 times in two years."
        ),
        evidence="Facts NVDA Revenues FY2023-FY2025",
    ),
    CourseQuestion(
        id="q4",
        kind="comparison",
        question="Compare Walmart's and Home Depot's capital expenditures in fiscal 2024.",
        expected_status="answered",
        expected=(
            "Walmart $20,606 million (year ended 2024-01-31); Home Depot $3,485 million (year "
            "ended 2025-02-02): Walmart spent about six times as much."
        ),
        evidence=(
            "Facts WMT PaymentsToAcquirePropertyPlantAndEquipment FY2024, "
            "HD PaymentsToAcquireProductiveAssets FY2024"
        ),
    ),
    CourseQuestion(
        id="q5",
        kind="out_of_scope",
        question="How did Apple's revenue change in fiscal 2024?",
        expected_status="out_of_scope",
        expected="Declined: Apple is not one of the course companies.",
        evidence="none: Apple is not in the dataset",
    ),
    CourseQuestion(
        id="q6",
        kind="unanswerable",
        question="What was Microsoft's net income in fiscal 2015?",
        expected_status="insufficient_evidence",
        expected="Not in the dataset: figures start at fiscal 2016 and 10-K text at fiscal 2023.",
        evidence="none: FY2015 is outside the dataset",
    ),
    CourseQuestion(
        id="q7",
        kind="dependent",
        question=(
            "In which of fiscal 2023 to 2025 was Walmart's net income lowest, and what does its "
            "10-K for that year say drove the decrease?"
        ),
        expected_status="answered",
        expected=(
            "Fiscal 2023: $11,680 million (FY2024 $15,511 million, FY2025 $19,436 million). The "
            "FY2023 10-K (Item 7): lower operating income, which included $3.3 billion of "
            "opioid-related legal settlement charges and $0.8 billion of reorganization and "
            "restructuring charges in Walmart International; a gross profit rate down 98 basis "
            "points (markdowns and merchandise mix in the U.S., higher supply chain costs, LIFO "
            "charges at Sam's Club); a higher effective tax rate; partly offset by lapping the "
            "prior year's debt extinguishment charges. The text reads which year to search from "
            "the figures: the second part depends on the first."
        ),
        evidence=(
            "Facts WMT NetIncomeLoss FY2023-FY2025; WMT FY2023 10-K Item 7 (#0103, #0110, #0112)"
        ),
    ),
)


def question_by_id(question_id: str) -> CourseQuestion:
    for question in QUESTIONS:
        if question.id == question_id:
            return question
    raise KeyError(f"{question_id!r} is not in the question set: {[q.id for q in QUESTIONS]}")
