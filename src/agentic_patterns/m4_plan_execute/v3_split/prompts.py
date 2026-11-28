"""The v3 prompts: planner, sub-question executor, fact extraction. The answer and the review
reuse Module 2's and Module 3's prompts unchanged.

Adapted from graphrag-benchmark `agent/sharadar_analyst/sharadar_analyst_prompts.py`
(`PLANNER_PROMPT`, `EXECUTOR_PROMPT`) and MIR `prompts/interrogation/knowledge.md`. The rule that
sub-questions follow what the tools need (one `get_figures` call takes several years) is the
course's: the source split every multi-period question per period.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.tools import BaseTool

from agentic_patterns.common.retrieval import RetrievedChunk
from agentic_patterns.common.tools import MODULE_4_STRATEGY_PROMPT, render_item, tool_catalogue
from agentic_patterns.m4_plan_execute.v3_split.plan import SubQuestion

# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------

PLANNER_PROMPT = """You plan how to answer ONE financial research question. You do not answer it \
and you never state a figure. Other steps run one tool-using agent per sub-question, in \
parallel, then answer the question from what they found.

Classify the question (`mode`):
- `point_lookup`: one figure or one fact. One sub-question.
- `multi_period`: the same thing over several fiscal years.
- `multi_part`: several different things (two companies, a figure and its reasons, two metrics).

Split by what the tools need, not by period alone:
- The reported figures of one company over several years are ONE sub-question: one get_figures \
call takes a list of years. Finding the concept names and fetching the figures are steps of that \
same sub-question, not two: a sub-question that only finds a concept name yields nothing the \
answer can use, and leaves the answer partial.
- Text from the 10-Ks needs one sub-question per company and fiscal year to read.
- Different companies are different sub-questions.

Rules:
- Each `text` is self-contained: it names the company, what to find and the fiscal years.
- Every sub-question asks for something the answer will state: figures or what a 10-K says. The \
agents look up concept names and section numbers themselves, inside the sub-question that needs \
them.
- `depends_on` only when a sub-question cannot start without another's result (for example, \
which year to read). Its text then says how to use that result ("the year found by s1"), and \
its `fiscal_years` stays empty when the year is what it depends on. Write ONE such \
sub-question, never one per possible result ("if fiscal 2025 is the lowest year..."): the agent \
that runs it sees s1's result.
- At most {max_sub_questions} sub-questions. Ids are s1, s2, ...
- Never write a figure that is not in the question.
- Put `sub_questions` last.

The agents' tools, described for your judgement only (you cannot call them):
{catalogue}"""


def build_planner_prompt(tools: Sequence[BaseTool], max_sub_questions: int) -> str:
    return PLANNER_PROMPT.format(
        max_sub_questions=max_sub_questions, catalogue=tool_catalogue(tools)
    )


def build_plan_message(state: Mapping[str, Any]) -> str:
    """The question and what Python already resolved from it (`common.analysis`)."""
    companies = ", ".join(state.get("tickers") or []) or "not named"
    years = ", ".join(f"FY{y}" for y in state.get("fiscal_years") or []) or "not named"
    return f"Question: {state['question']}\n\nCompanies: {companies}. Fiscal years: {years}."


# ---------------------------------------------------------------------------
# Executor: one loop per sub-question
# ---------------------------------------------------------------------------

EXECUTOR_PROMPT = MODULE_4_STRATEGY_PROMPT + """

You gather evidence for ONE sub-question of a larger question; other steps answer the question \
from what you find. Call the tools; you can call several at once. When the results cover the \
sub-question, reply with a short summary of what they show, citing each figure and passage by its \
reference in square brackets exactly as the tool gave it, and make no tool call. Never compute or \
estimate a figure yourself. If the tools have nothing for the sub-question, say so.

When the sub-question refers to another one's result ("the year found by s1"), that result is \
shown below it: take the company and fiscal year from it, and filter your calls by them."""


def build_sub_question_message(sub: SubQuestion, context: str = "") -> str:
    years = ", ".join(f"FY{y}" for y in sub.fiscal_years) or "not specified"
    message = f"Sub-question ({sub.id}): {sub.text}\nFiscal years: {years}"
    return message + (f"\n\n{context}" if context else "")


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

EXTRACT_PROMPT = """You extract facts for ONE sub-question from 10-K passages. Each passage starts \
with its reference in square brackets.

Rules:
- One fact per item: one sentence that names the company and the fiscal year and states one \
thing the passages say that the sub-question needs.
- Write every figure exactly as the passage writes it: the same number and the same unit word. \
A fact whose figures are not in the passages it cites is discarded.
- `refs`: the references of the passages that state it, exactly as given, without brackets.
- Only what the passages say: no outside knowledge, no computed figures. If nothing is relevant, \
return no facts."""


def build_extract_message(sub: SubQuestion, chunks: Sequence[RetrievedChunk]) -> str:
    passages = "\n\n".join(render_item(c) for c in chunks)
    return f"Sub-question ({sub.id}): {sub.text}\n\nPassages:\n{passages}"
