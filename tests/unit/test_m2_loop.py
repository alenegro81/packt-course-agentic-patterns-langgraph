"""Module 2a: the classic ReAct loop and its guards; tools from the JSON catalogue."""

import json

import pytest
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END

from agentic_patterns.m2_react.dynamic_tools import CATALOGUE, load_catalogue, make_tool
from agentic_patterns.m2_react.loop import (
    REACT_PROMPT,
    after_model,
    after_tools,
    call_key,
    call_model,
    run_call,
    run_tools,
    screen_call,
)
from tests.unit.llm_fakes import FAKE_TOOLS, FakeLLM, ai, fake_search

KNOWN = {t.name for t in FAKE_TOOLS}


def test_call_key_ignores_argument_order():
    assert call_key("t", {"a": 1, "b": [2]}) == call_key("t", {"b": [2], "a": 1})
    assert call_key("t", {"a": 1}) != call_key("t", {"a": 2})


@pytest.mark.parametrize(
    ("name", "args", "index", "seen", "reason"),
    [
        ("fake_search", {"query": "x"}, 0, [], None),
        ("fake_search", {"query": "x"}, 4, [], "Not run: at most 4 calls per round."),
        ("nope", {}, 0, [], "Not run: there is no tool 'nope'."),
        ("fake_search", {"query": "x"}, 0, [call_key("fake_search", {"query": "x"})],
         "Not run: the same call"),
    ],
)
def test_screen_call(name, args, index, seen, reason):
    found = screen_call(name, args, index=index, seen=seen, known=KNOWN, max_calls_per_round=4)
    assert found == reason if reason is None else found.startswith(reason)


def test_run_call_turns_a_failure_into_text():
    message = run_call(FAKE_TOOLS[2], {"name": "broken", "args": {"x": 1}, "id": "c1"})
    assert message.status == "error" and message.tool_call_id == "c1"
    assert message.content == "Error: RuntimeError: service down"
    bad_args = run_call(fake_search, {"name": "fake_search", "args": {}, "id": "c2"})
    assert bad_args.content.startswith("Error: ValidationError")


def test_run_call_keeps_the_artifact():
    message = run_call(fake_search, {"name": "fake_search", "args": {"query": "x"}, "id": "c1"})
    assert len(message.artifact.items) == 2 and message.content.startswith("[TSLA FY2025")


def test_call_model_sends_the_system_prompt_and_counts_rounds():
    llm = FakeLLM(ai("", ("fake_search", {"query": "x"})), ai("The answer."))
    state = {"messages": [HumanMessage("q")], "rounds": 0}
    out = call_model(state, llm_with_tools=llm)
    assert out["rounds"] == 1 and out["stopped_because"] == ""
    assert llm.prompts[0][0] == SystemMessage(REACT_PROMPT)
    out = call_model({**state, "rounds": 1}, llm_with_tools=llm)
    assert out["rounds"] == 2 and out["stopped_because"] == "done"


def test_run_tools_applies_the_guards():
    calls = ai(
        "",
        ("fake_search", {"query": "x"}),
        ("fake_search", {"query": "x"}),  # duplicate in the same round
        ("nope", {}),
        ("broken", {"x": 1}),
        ("fake_figures", {"company": "WMT"}),  # fifth call: over the cap
    )
    out = run_tools({"messages": [calls], "rounds": 1, "seen": []}, tools=FAKE_TOOLS, max_rounds=8)
    contents = [m.content for m in out["messages"]]
    assert [m.tool_call_id for m in out["messages"]] == ["id0", "id1", "id2", "id3", "id4"]
    assert contents[0].startswith("[TSLA FY2025")
    assert contents[1].startswith("Not run: the same call")
    assert contents[2].startswith("Not run: there is no tool")
    assert contents[3].startswith("Error: RuntimeError")
    assert contents[4] == "Not run: at most 4 calls per round."
    assert out["seen"] == [call_key("fake_search", {"query": "x"}), call_key("broken", {"x": 1})]
    assert out["stopped_because"] == ""


def test_run_tools_remembers_earlier_rounds_and_stops_at_the_budget():
    seen = [call_key("fake_search", {"query": "x"})]
    state = {"messages": [ai("", ("fake_search", {"query": "x"}))], "rounds": 3, "seen": seen}
    out = run_tools(state, tools=FAKE_TOOLS, max_rounds=3)
    assert out["messages"][0].content.startswith("Not run: the same call")
    assert out["stopped_because"] == "round_budget"


def test_routers_only_read_the_exit_reason():
    assert after_model({"stopped_because": ""}) == "run_tools"
    assert after_model({"stopped_because": "done"}) == END
    assert after_tools({"stopped_because": ""}) == "call_model"
    assert after_tools({"stopped_because": "round_budget"}) == END


class FakeRunner:
    def __init__(self, rows):
        self.rows, self.calls = rows, []

    def __call__(self, cypher, params):
        self.calls.append((cypher, params))
        return self.rows


def test_make_tool_runs_the_query_with_the_arguments():
    definition = {"name": "list_x", "description": "Lists x.", "query": "MATCH ... $ticker",
                  "parameters": {"ticker": {"type": "string", "description": "A ticker."},
                                 "year": {"type": "integer", "description": "A year."}}}
    run = FakeRunner([{"fiscal_year": 2024}])
    tool = make_tool(definition, run=run)
    assert tool.name == "list_x" and tool.description == "Lists x."
    schema = tool.tool_call_schema.model_json_schema()
    assert schema["required"] == ["ticker", "year"]
    assert schema["properties"]["year"]["type"] == "integer"
    assert json.loads(tool.invoke({"ticker": "WMT", "year": "2024"})) == [{"fiscal_year": 2024}]
    assert run.calls == [("MATCH ... $ticker", {"ticker": "WMT", "year": 2024})]


def test_the_catalogue_loads_and_its_overlapping_tools_point_to_each_other():
    tools = {t.name: t for t in load_catalogue(run=FakeRunner([]))}
    assert len(tools) == len(json.loads(CATALOGUE.read_text()))
    assert "get_figure_by_exact_concept" in tools["search_concepts_by_words"].description
    assert "search_concepts_by_words" in tools["get_figure_by_exact_concept"].description
