"""common.analysis, common.answers and common.metering: the pieces every module shares."""

import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from agentic_patterns.common.analysis import QueryAnalysis, analyse
from agentic_patterns.common.answers import decline, insufficient_message, status_of
from agentic_patterns.common.metering import CallMeter
from tests.unit.llm_fakes import FakeLLM


def _analysis(companies, years=(), in_report=True):
    return QueryAnalysis(reasoning="", companies=list(companies), fiscal_years=list(years),
                         metrics=[], search_query="", in_annual_report=in_report)


def test_analyse_decides_scope_in_python():
    out = analyse({"question": "q"}, llm=FakeLLM(_analysis(["Walmart Inc.", "HD"], [2024, 2024])))
    assert out["tickers"] == ["WMT", "HD"] and out["fiscal_years"] == [2024]
    assert out["next"] == "retrieve"


@pytest.mark.parametrize(
    "analysis",
    [_analysis(["Apple"]), _analysis(["Walmart", "Apple"]), _analysis([]),
     _analysis(["Walmart"], in_report=False)],
)
def test_analyse_declines(analysis):
    assert analyse({"question": "q"}, llm=FakeLLM(analysis))["next"] == "decline"


def test_analyse_defaults_to_the_latest_10k():
    assert analyse({"question": "q"}, llm=FakeLLM(_analysis(["Tesla"])))["fiscal_years"] == [2025]


@pytest.mark.parametrize(
    ("coverage", "missing", "status"),
    [("full", [], "answered"), ("full", ["HD"], "partial"), ("partial", [], "partial"),
     ("none", [], "insufficient_evidence")],
)
def test_status_of(coverage, missing, status):
    assert status_of(coverage, missing) == status


def test_decline_names_the_companies_not_covered():
    out = decline({"analysis": _analysis(["Apple", "Walmart"])})
    assert out["status"] == "out_of_scope"
    assert out["answer"].endswith("(Apple is not covered).")
    assert decline({})["answer"].endswith("from their SEC filings.")


def test_insufficient_message():
    assert insufficient_message(["MSFT"], [2015]).startswith(
        "No 10-K text or reported figures for MSFT (FY2015)"
    )


def _result(input_tokens=None):
    """A model call's result; without usage when `input_tokens` is None (some providers)."""
    usage = None
    if input_tokens is not None:
        usage = {"input_tokens": input_tokens, "output_tokens": 1, "total_tokens": input_tokens + 1}
    message = AIMessage("ok", usage_metadata=usage)
    return LLMResult(generations=[[ChatGeneration(message=message)]])


def test_call_meter():
    meter = CallMeter()
    for tokens in (1200, 3400, None):
        meter.on_llm_end(_result(tokens))
    assert meter.summary() == {"llm_calls": 3, "max_input_tokens": 3400, "total_input_tokens": 4600}
    assert CallMeter().summary()["max_input_tokens"] == 0
