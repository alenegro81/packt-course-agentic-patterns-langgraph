"""The state of the v3 agent. Its keys reuse the names Module 2 and Module 3 read (`knowledge`,
`evidence`, `attempts`, `answer_feedback`, `answer_retries`, `retrieval_retries`, `review_log`,
`next`), so Module 3's `check` node and the answer and review prompts work unchanged.

The model-call counter and the budget are not state: they are bound into the nodes with
`functools.partial`, one compiled graph per question.
"""

import operator
from typing import Annotated, Any, TypedDict

from agentic_patterns.common.analysis import QueryAnalysis
from agentic_patterns.common.tools import Evidence
from agentic_patterns.m2_react.extended.state import CallRecord
from agentic_patterns.m3_reflection.verdict import ReviewVerdict
from agentic_patterns.m4_plan_execute.v3_split.execute import SubQuestionResult
from agentic_patterns.m4_plan_execute.v3_split.extract import KnownFact
from agentic_patterns.m4_plan_execute.v3_split.plan import QuestionPlan


class PlanExecuteState(TypedDict):
    question: str
    # analyse (common.analysis)
    analysis: QueryAnalysis | None
    tickers: list[str]
    fiscal_years: list[int]
    # plan
    plan: QuestionPlan
    plan_notes: list[str]  # validate_plan's corrections
    pending: list[str]  # sub-question ids for the next execute pass
    # execute
    results: dict[str, SubQuestionResult]
    fresh: list[str]  # the ids the last execute pass ran: extract (re)reads these
    evidence: list[Evidence]  # every item found, all sub-questions (Module 3's check reads it)
    attempts: list[CallRecord]  # every call, all sub-questions (the reviewer reads it)
    feedback: str  # the reviewer's, for a retrieval retry
    # extract
    facts: list[KnownFact]
    dropped: list[dict[str, Any]]  # facts that failed verification: sub-question, statement, why
    knowledge: str  # the verified facts by sub-question: all that the answer sees
    # answer / check / review
    answer: str
    status: str
    missing: list[str]  # sub-questions with no verified fact
    covered: list[str]
    answer_feedback: str
    answer_retries: int
    retrieval_retries: int
    verdict: ReviewVerdict | None
    review_log: Annotated[list[str], operator.add]  # check, review, budget refusals
    next: str
