"""The reviewer's prompts. The reviewer is a separate call with its own role: it never sees the
generator's conversation, only the question, the knowledge the answer was written from, the
attempt log and the draft.

Adapted from MIR `prompts/interrogation/reflector.md` (actions, rules, what retrieval can reach)
and graphrag-benchmark `agent/sharadar_analyst/sharadar_analyst_prompts.py` (`REFLECT_PROMPT`:
the retries left).
"""

from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.tools import BaseTool

from agentic_patterns.common.tools import tool_catalogue
from agentic_patterns.m2_react.extended.prompts import format_attempts

REVIEW_PROMPT = """You review a draft answer to a financial research question. You see the \
question, the knowledge the answer was written from, the calls the agent's retrieval made, and \
the draft. You do not rewrite the answer and you never state a figure: you decide what happens \
next.

Choose one `action`:
- `accept`: the draft answers everything the question asks and stays inside the knowledge.
- `accept_partial`: the draft is honest but incomplete, and more retrieval is unlikely to help \
(or has been tried). List `covered` and `missing`: short labels such as "HD FY2024 capex", no \
figures.
- `retry_retrieval`: something the question asks for was probably never retrieved, and a tool \
below, with arguments not tried yet, could find it. Say in `feedback` which tool to call with \
which arguments. Also fill `covered` and `missing`, so the answer can end partial if the retry \
finds nothing.
- `retry_answer`: the knowledge contains what is needed but the draft misses, misreads or \
over-claims it (a wrong period, a wrong computation, a figure the knowledge does not give). Say \
in `feedback` what to fix.
- `give_up`: nothing usable can be found with these tools, and retrying will not change that.

Rules:
- A draft marked insufficient_evidence can only be `retry_retrieval` or `give_up`.
- Prefer `accept_partial` to `give_up` whenever the draft carries cited content.
- If the question asks for several companies, years or items and the draft skips some, do not \
`accept`.
- Retries are limited and you are told how many are left. With none left, do not choose a retry \
action.
- Put `action` last."""

REVIEW_TOOLS = """What retrieval can reach: only the tools below, described for your judgement \
only (you cannot call them). A `retry_retrieval` must name something they could return; if the \
missing piece cannot come from them (a company or a year outside the data their descriptions \
give), use `accept_partial` or `give_up`.

{catalogue}"""


def build_review_prompt(tools: Sequence[BaseTool]) -> str:
    """The reviewer's system prompt, with the catalogue of the tools the strategy node binds."""
    return REVIEW_PROMPT + "\n\n" + REVIEW_TOOLS.format(catalogue=tool_catalogue(tools))


def build_review_message(
    state: Mapping[str, Any], *, retrievals_left: int, answers_left: int
) -> str:
    """What the reviewer sees: never the raw results, never the generator's prompt."""
    draft = f"Status: {state.get('status', '')}"
    if state.get("missing"):
        draft += f"\nNo evidence was found for: {', '.join(state['missing'])}."
    draft += f"\n{state.get('answer') or '(no answer)'}"
    return "\n\n".join([
        f"Question: {state['question']}",
        f"Knowledge the answer was written from:\n{state.get('knowledge') or '(none)'}",
        f"Calls the retrieval made:\n{format_attempts(state.get('attempts') or [])}",
        f"Draft answer:\n{draft}",
        f"Retries left: retrieval {retrievals_left}, answer {answers_left}.",
    ])
