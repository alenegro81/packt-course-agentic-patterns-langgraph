"""State and LLM-facing schemas of the extended ReAct agent.

Adapted from packt-course-beyond-graphrag `agent/state.py` (`AgentState`, `RetrievalGrade`):
the decision field of `RetrievalGrade` moved last, and the attempt log follows graphrag-benchmark
(`retrievers_tried`).
"""

import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import ToolCall
from pydantic import BaseModel, Field

from agentic_patterns.common.analysis import QueryAnalysis
from agentic_patterns.common.tools import Evidence


class CallRecord(TypedDict):
    """One line of the attempt log: what was called and what came back, not the results."""

    tool: str
    args: dict[str, Any]
    ran: bool  # False when a guard stopped it
    new: int  # items not seen in earlier rounds
    outcome: str  # one line: what came back and from where, why it did not run, or the error
    refs: list[str]  # the new items' refs: which call found which evidence (Module 5's trace)


class ExtendedState(TypedDict):
    question: str
    # analyse (common.analysis)
    analysis: QueryAnalysis | None
    tickers: list[str]
    fiscal_years: list[int]
    # strategy
    rounds: int
    thinking: str  # the last <thinking>: shown to the next round and to the grader
    planned: list[ToolCall]
    # execute
    attempts: Annotated[list[CallRecord], operator.add]
    evidence: Annotated[list[Evidence], operator.add]  # every new item, the whole run
    round_results: list[str]  # this round's results, as the grader reads them
    # evaluate
    knowledge: str  # the growing knowledge: all that the answer sees
    feedback: str
    retrieval_stop: str  # "" | "sufficient" | "round_budget" | "no_more_calls"
    # answer
    answer: str
    missing: list[str]  # companies the question names with no evidence
    status: str
    next: str


class RetrievalGrade(BaseModel):
    """The grader's verdict on one round. Reasoning fields first, decision last."""

    knowledge: str = Field(
        description="The complete, self-contained knowledge needed to answer the question: every "
        "relevant figure and statement, each with its reference in square brackets exactly as "
        "the results give it. Carry forward everything still relevant from earlier rounds and add "
        "what is new: this replaces the results, which are not passed on. Name any part of the "
        "question that no available tool can provide."
    )
    feedback: str = Field(
        description="If not sufficient: exactly what is missing, and which available tool to "
        "call next with which arguments; never a source that is not one of the tools. Empty when "
        "sufficient."
    )
    sufficient: bool = Field(
        description="True when the knowledge answers the question, or when no available tool "
        "could close what is still missing."
    )
