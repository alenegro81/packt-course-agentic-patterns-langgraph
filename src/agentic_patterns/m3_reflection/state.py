"""The state of the reflecting agent: the 2b state plus what the check and the reviewer write."""

import operator
from typing import Annotated

from agentic_patterns.m2_react.extended.state import ExtendedState
from agentic_patterns.m3_reflection.verdict import ReviewVerdict


class ReflectionState(ExtendedState):
    # check / review
    answer_feedback: str  # what the next answer must fix: a guard problem or the reviewer's
    answer_retries: int  # one counter, whoever asks for the retry (guard or reviewer)
    retrieval_retries: int
    verdict: ReviewVerdict | None  # the last one
    covered: list[str]  # from the verdict, when the answer ends partial
    review_log: Annotated[list[str], operator.add]  # one line per check or review decision
