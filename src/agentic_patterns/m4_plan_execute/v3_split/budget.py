"""The v3 budget: enforced in Python, never by the model.

`CallCounter` charges every model call of one question's run, across the parallel sub-question
loops. `spend(reserve)` lets a caller hold calls back: the loops pass what the stages after them
will need, so a wide fan-out cannot starve extraction, the answer and the review. (Found the hard
way in MIR: a ten-year fan-out spent 55 of 60 calls and left nothing for the answer.)

`CallMeter` (`common.metering`) measures a run; `CallCounter` enforces its budget. On the same run
they must agree.

Adapted from graphrag-benchmark `agent/sharadar_analyst/sharadar_analyst_schemas.py`
(`AnalystBudget`) and `sharadar_analyst_evidence.py` (`LlmCallCounter`), and MIR
`agents/interrogation/graph.py` (`downstream_reserve`, one extraction per sub-question).
"""

import threading
from dataclasses import dataclass


@dataclass(frozen=True)
class PlanBudget:
    max_sub_questions: int = 6
    max_rounds_per_sub_question: int = 3
    max_calls_per_round: int = 4
    max_parallel: int = 4
    max_retrieval_retries: int = 1
    max_answer_retries: int = 1
    # Measured (Azure gpt-5.4-mini, 2026-11-27): 7-10 calls for q1-q6, 23 for q7 after one answer
    # retry and one retrieval retry; 30 leaves room for one retry pass.
    max_llm_calls: int = 30


class CallCounter:
    """One question's model-call budget, shared by the parallel loops. They run in threads, so
    the check and the increment happen under a lock."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.used = 0
        self._lock = threading.Lock()

    @property
    def remaining(self) -> int:
        return self.limit - self.used

    def spend(self, reserve: int = 0) -> bool:
        """Charge one call, unless that would eat into the `reserve` calls this caller must leave
        for later stages. False: make no call."""
        with self._lock:
            if self.used >= self.limit - reserve:
                return False
            self.used += 1
            return True

    def __repr__(self) -> str:
        return f"CallCounter({self.used} of {self.limit} used)"


def downstream_reserve(n_extractions: int, answers_left: int) -> int:
    """The calls the executor loops may not spend: at most one extraction per sub-question being
    retrieved, the answer, the answer retries still allowed, and the review."""
    return n_extractions + 1 + answers_left + 1
