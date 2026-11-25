"""Prompts of the extended ReAct agent. Tool behaviour is never described here: the strategy
model gets the tools' docstrings through `bind_tools`, and the grader through `tool_catalogue`.

Adapted from packt-course-beyond-graphrag `agent/prompts.py` (strategy, retrieval-grading and
answer prompts) and graphrag-benchmark `agent/advanced_question_answering/prompts/strategy.md`
(thinking template, rules) and `retrieval_helpers.py` (`get_previous_attempts_summary`).
"""

from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.tools import BaseTool

from agentic_patterns.common.tools import tool_catalogue
from agentic_patterns.m2_react.extended.state import CallRecord
from agentic_patterns.m2_react.loop import call_key

# ---------------------------------------------------------------------------
# Strategy
# ---------------------------------------------------------------------------

STRATEGY_RULES = """You plan the next tool calls; you do not answer the question. Another step \
reads the results and keeps what matters in the knowledge you are shown.

Rules:
1. Write your <thinking> first, then call the tools. You can call several tools at once.
2. Never repeat a call from the attempt log (same tool, same arguments): its result is already \
in the knowledge.
3. If a tool found nothing twice, change approach: another tool, other words, other filters.

Thinking template:
<thinking>
MISSING: what the question still needs
WHAT WE HAVE: the facts already in the knowledge
PREVIOUS ATTEMPTS: what failed, and why
MY APPROACH: the tools and their key arguments (companies, fiscal years, Items, concepts), and why
EXPECTED OUTCOME: what these calls return if they work
</thinking>"""


def format_attempts(attempts: Sequence[CallRecord]) -> str:
    """The attempt log, one line per call: what was called and what came back, never the
    results themselves."""
    if not attempts:
        return "None yet."
    return "\n".join(
        f"{i}. {call_key(a['tool'], a['args'])} -> {a['outcome']}"
        for i, a in enumerate(attempts, 1)
    )


def _scope(state: Mapping[str, Any]) -> str:
    companies = ", ".join(state.get("tickers") or []) or "not named"
    years = ", ".join(f"FY{y}" for y in state.get("fiscal_years") or []) or "not named"
    return f"Companies: {companies}. Fiscal years: {years}."


def build_strategy_message(state: Mapping[str, Any]) -> str:
    """What the strategy model sees: the question, the knowledge so far, its own last thinking,
    the evaluator's feedback and the attempt log; never the raw results."""
    parts = [
        f"Question: {state['question']}",
        f"Scope (from the question): {_scope(state)}",
        f"Round: {state.get('rounds', 0) + 1}",
        f"Knowledge so far:\n{state.get('knowledge') or '(nothing yet)'}",
    ]
    if state.get("thinking"):
        parts.append(f"Your thinking in the previous round:\n{state['thinking']}")
    if state.get("feedback"):
        parts.append(f"Feedback from the evaluator:\n{state['feedback']}")
    parts.append(f"Calls made so far:\n{format_attempts(state.get('attempts') or [])}")
    parts.append("Plan the next tool calls.")
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Grader (evaluate)
# ---------------------------------------------------------------------------

GRADER_PREAMBLE = """You grade the retrieval of a financial research agent. Each round you \
1. rewrite the knowledge: everything found so far that the question needs, with its references; \
2. decide whether it is sufficient to answer; 3. if not, say what to retrieve next. You call no \
tools yourself: you read what the agent's tools returned and reply with your grade only."""

# The catalogue is described, not bound: a model that reads a tool list may try to call a tool
# instead of grading (gpt-oss:20b on Ollama did), hence "you cannot call them".
# Without the catalogue, the grader judges against an ideal answer and asks for sources the agent
# cannot call ("check Bloomberg", "the company's website"), burning every retry (SOURCE_MAP [S2.7]).
GRADER_TOOLS = """The agent's ONLY sources are the tools below: it cannot browse the web or use \
any database not listed here. Judge sufficiency against what these tools can return, not an \
ideal answer. When the question asks for something no tool covers (a company or a year outside \
the data their descriptions give), that is a permanent gap: say so in the knowledge and mark it \
sufficient once every tool that could help has been tried. Suggest another round only when a \
tool below, not yet tried with these arguments, could close the gap. A call repeated with the \
same arguments returns the same result; several differently worded searches that found nothing \
mean the text does not contain it.

`sufficient` must agree with your feedback: if you conclude that nothing left to try could \
close the gap, that means sufficient=True.

The agent's tools, described for your judgement only (you cannot call them):
{catalogue}"""


def build_grader_prompt(tools: Sequence[BaseTool] | None) -> str:
    """The grader's system prompt, built from the same tool list the strategy node binds. Pass
    None to see what a grader without the catalogue asks for."""
    if tools is None:
        return GRADER_PREAMBLE
    return GRADER_PREAMBLE + "\n\n" + GRADER_TOOLS.format(catalogue=tool_catalogue(tools))


def build_grade_message(state: Mapping[str, Any], max_rounds: int) -> str:
    """What the grader sees: the knowledge from earlier rounds and this round's results only."""
    results = "\n\n".join(state.get("round_results") or []) or "(no results this round)"
    return "\n\n".join([
        f"Question: {state['question']}",
        f"Scope (from the question): {_scope(state)}",
        f"Round {state.get('rounds', 0)} of at most {max_rounds}.",
        f"Knowledge from earlier rounds:\n{state.get('knowledge') or '(none yet)'}",
        f"The strategy's thinking this round:\n{state.get('thinking') or '(none)'}",
        f"Results of this round:\n{results}",
        f"Calls made so far:\n{format_attempts(state.get('attempts') or [])}",
    ])


# ---------------------------------------------------------------------------
# Answer
# ---------------------------------------------------------------------------

ANSWER_PROMPT = """You answer research questions for financial analysts, using only the \
knowledge below: you do not see the documents it was taken from. Cite the references in square \
brackets exactly as the knowledge gives them. Fiscal years are named as each company names them. \
If the knowledge does not answer part of the question, say so; do not use outside knowledge."""


def build_answer_message(state: Mapping[str, Any], missing: Sequence[str]) -> str:
    parts = [f"Question: {state['question']}", f"Knowledge:\n{state.get('knowledge') or '(none)'}"]
    if state.get("retrieval_stop") == "round_budget":
        parts.append("Retrieval stopped at its round budget: the knowledge may be incomplete.")
    if missing:
        parts.append(f"No evidence was found for: {', '.join(missing)}.")
    if state.get("answer_feedback"):  # set by Module 3's check and review nodes
        parts.append(f"Your previous answer was rejected. Fix this:\n{state['answer_feedback']}")
    return "\n\n".join(parts)
