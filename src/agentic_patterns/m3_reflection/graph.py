"""The reflecting agent wired: Module 2b's extended ReAct plus Module 3's check and reviewer.

    analyse ─┬→ decline
             └→ strategy ⇄ execute → evaluate → answer → check ─┬→ answer
                   ^                                            ├→ review ─┬→ strategy
                   └────────────────────────────────────────────┘          ├→ answer
                                                                            └→ END

Taught in the Module 3 notebook (§3.5), where it was first written; moved here so that Module 4
v3 can run it once per sub-question.
"""

from functools import partial

from langchain_core.exceptions import OutputParserException
from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy
from pydantic import ValidationError

from agentic_patterns.common.analysis import analyse
from agentic_patterns.common.answers import decline
from agentic_patterns.m2_react.extended import nodes
from agentic_patterns.m2_react.extended.prompts import build_grader_prompt
from agentic_patterns.m3_reflection import nodes as m3
from agentic_patterns.m3_reflection.prompts import build_review_prompt
from agentic_patterns.m3_reflection.state import ReflectionState

# A structured-output node whose reply does not parse is run again, up to three times.
PARSE_RETRY = RetryPolicy(max_attempts=3, retry_on=(OutputParserException, ValidationError))


def build_reflecting(llm, tools, strategy_prompt, *, max_rounds=4, max_answer_retries=1,
                     max_retrieval_retries=1, reviewer=None):
    """The compiled graph. `reviewer`: another model for the review (Module 3 scripts one)."""
    budgets = {"max_answer_retries": max_answer_retries,
               "max_retrieval_retries": max_retrieval_retries}
    builder = StateGraph(ReflectionState)
    builder.add_node("analyse", partial(analyse, llm=llm), retry_policy=PARSE_RETRY)
    builder.add_node("decline", decline)
    builder.add_node("strategy", partial(nodes.strategy, llm=llm, tools=tools,
                                         prompt=strategy_prompt))
    builder.add_node("execute", partial(nodes.execute, tools=tools))
    builder.add_node("evaluate", partial(nodes.evaluate, llm=llm,
                                         system_prompt=build_grader_prompt(tools),
                                         max_rounds=max_rounds), retry_policy=PARSE_RETRY)
    builder.add_node("answer", partial(nodes.answer, llm=llm), retry_policy=PARSE_RETRY)
    # Module 3: a check in plain Python, then an independent reviewer
    builder.add_node("check", partial(m3.check, **budgets))
    builder.add_node("review", partial(m3.review, llm=reviewer or llm,
                                       system_prompt=build_review_prompt(tools), **budgets),
                     retry_policy=PARSE_RETRY)

    builder.add_edge(START, "analyse")
    builder.add_conditional_edges("analyse", nodes.route,
                                  {"retrieve": "strategy", "decline": "decline"})
    builder.add_conditional_edges("strategy", nodes.route, ["execute", "answer"])
    builder.add_edge("execute", "evaluate")
    builder.add_conditional_edges("evaluate", nodes.route, ["strategy", "answer"])
    builder.add_edge("answer", "check")
    builder.add_conditional_edges("check", nodes.route,
                                  {"answer": "answer", "review": "review", "end": END})
    builder.add_conditional_edges("review", nodes.route,
                                  {"strategy": "strategy", "answer": "answer", "end": END})
    builder.add_edge("decline", END)
    return builder.compile()
