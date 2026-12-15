"""Module 3: the numeric guard, route_review, the check and review nodes, the two-pass example."""

import pytest

from agentic_patterns.common.tools import MODULE_2_TOOLS
from agentic_patterns.m2_react.extended.prompts import build_answer_message
from agentic_patterns.m3_reflection.guard import (
    check_draft,
    cited_refs,
    figures,
    next_after_check,
    resolve,
    unverified_figures,
)
from agentic_patterns.m3_reflection.nodes import check, review
from agentic_patterns.m3_reflection.prompts import build_review_message, build_review_prompt
from agentic_patterns.m3_reflection.two_pass import (
    Risk,
    RiskList,
    keep_shown_refs,
    merge_risks,
    two_pass_risks,
)
from agentic_patterns.m3_reflection.verdict import ReviewVerdict, route_review
from tests.unit.llm_fakes import FakeLLM, chunk, fact

NVDA = [fact("NVDA", fy, "Revenues", v)
        for fy, v in ((2023, 26_974e6), (2024, 60_922e6), (2025, 130_497e6))]
REFS = "[NVDA FY2023 Revenues; NVDA FY2025 Revenues]"
Q3 = "How did NVIDIA's revenue change from fiscal 2023 to fiscal 2025?"


# --- guard: reading figures -------------------------------------------------


def test_figures_reads_scale_and_kind():
    found = figures("$130.5 billion, $19,436M, 3.8x, about 4.8 times, 384%, 12.5 percent")
    assert [(f.value, f.places, f.scale, f.kind) for f in found] == [
        (130.5, 1, 1e9, "amount"), (19436, 0, 1e6, "amount"), (3.8, 1, 1, "times"),
        (4.8, 1, 1, "times"), (384, 0, 1, "percent"), (12.5, 1, 1, "percent"),
    ]


def test_years_dates_and_references_are_not_figures():
    text = ("In fiscal 2025 (FY2025, year ended January 31, 2025-01-31; 31 Jan) "
            "[WMT FY2025 10-K Item 7 #0123] see Item 1A")
    assert figures(text) == []


# --- guard: verifying figures -----------------------------------------------


@pytest.mark.parametrize(
    "answer",
    [
        "Revenue rose from $26,974 million to $130,497 million",
        "from $27.0 billion to $130.5 billion",
        "from $27 billion to $130 billion",
        "about 4.8 times",  # 130,497 / 26,974 = 4.838
        "an increase of roughly 384%",  # (4.838 - 1) x 100
        "up $103.5 billion",  # the difference
        "3 years of growth",  # a count
    ],
)
def test_verified_figures(answer):
    assert unverified_figures(answer, NVDA, Q3) == {}


@pytest.mark.parametrize(
    ("answer", "bad"),
    [
        ("about 3.8x (roughly 384%)", ["3.8x"]),  # Module 2's q3 answer
        ("$131 billion in fiscal 2025", ["131 billion"]),  # 130.497 rounds to 130
        ("a 4.8% increase", ["4.8%"]),  # a ratio is not a percentage
        ("$26,974 million, 7.1x, then 7.1x again", ["7.1x"]),  # each bad figure once
    ],
)
def test_unverified_figures(answer, bad):
    assert list(unverified_figures(answer, NVDA, Q3)) == bad


def test_numbers_in_the_question_and_in_cited_passages_are_allowed():
    passage = chunk(3, text="Gross margin was 24.1% and we have 2,100 stores.")
    assert unverified_figures("24.1% and 2,100 stores", [passage]) == {}
    assert unverified_figures("over $500 million", [], "Did it spend over $500 million?") == {}


def test_each_unverified_figure_comes_with_the_closest_supported_value():
    bad = unverified_figures("about 3.84x (roughly +383.6%), $131 billion, 7%", NVDA, Q3)
    assert bad == {
        "3.84x": "4.84x = NVDA FY2025 Revenues / NVDA FY2023 Revenues",
        "383.6%": "383.8% = the change from NVDA FY2023 Revenues to NVDA FY2025 Revenues",
        "131 billion": "130 billion = NVDA FY2025 Revenues",
        "7%": "",  # the nearest, 21%, is three times as much: not a slip
    }
    assert unverified_figures("12.5%", [fact()]) == {"12.5%": ""}  # nothing of that kind
    # FY2024 was never cited: the nearest cited figure is unrelated, so no hint
    assert unverified_figures("$60,922M", NVDA[::2]) == {"60,922M": ""}


def test_derived_figures_need_the_same_unit():
    shares = fact("NVDA", 2025, "Shares", 24_000e6)
    shares = shares.__class__(**{**shares.__dict__, "unit": "shares"})
    assert list(unverified_figures("5.4x", [NVDA[2], shares])) == ["5.4x"]


# --- guard: references and the problem --------------------------------------


def test_cited_refs_splits_and_deduplicates():
    assert cited_refs("a [X; Y] b [Y] c [Z, W]") == ["X", "Y", "Z", "W"]


def test_resolve_ignores_case_and_spacing():
    cited, unknown = resolve(["nvda  FY2025 revenues", "NVDA FY2015 Revenues"], NVDA)
    assert cited == [NVDA[2]] and unknown == ["NVDA FY2015 Revenues"]


def test_check_draft():
    good = f"From $27.0 billion to $130.5 billion, about 4.8 times {REFS}."
    assert check_draft(good, "answered", NVDA, Q3) is None
    bad = check_draft(f"About 3.8x (roughly 384%) {REFS}.", "answered", NVDA, Q3)
    assert "3.8x (closest supported: 4.8x = NVDA FY2025 Revenues / NVDA FY2023 Revenues)" in bad
    assert "384%" not in bad
    assert "cites no evidence" in check_draft("About $130.5 billion.", "answered", NVDA)
    unknown = check_draft("$130.5 billion [NVDA FY2026 Revenues]", "partial", NVDA)
    assert "['NVDA FY2026 Revenues'] match no retrieved evidence" in unknown
    assert check_draft("Nothing found, 3.8x.", "insufficient_evidence", []) is None


@pytest.mark.parametrize(
    ("problem", "status", "answers_left", "retrievals_left", "expected"),
    [
        ("bad", "answered", 1, 1, "answer"),
        ("bad", "answered", 0, 1, "end"),
        (None, "answered", 0, 0, "review"),
        (None, "partial", 0, 0, "review"),
        (None, "insufficient_evidence", 1, 1, "review"),
        (None, "insufficient_evidence", 1, 0, "end"),
    ],
)
def test_next_after_check(problem, status, answers_left, retrievals_left, expected):
    assert next_after_check(problem, status, answers_left=answers_left,
                            retrievals_left=retrievals_left) == expected


# --- route_review -----------------------------------------------------------


def _verdict(action, missing=(), covered=(), feedback="fb"):
    return ReviewVerdict(feedback=feedback, covered=list(covered), missing=list(missing),
                         action=action)


@pytest.mark.parametrize(
    ("action", "status", "missing", "left", "expected"),
    [
        # retries granted while the budget lasts
        ("retry_retrieval", "answered", [], 1, ("strategy", None)),
        ("retry_answer", "answered", [], 1, ("answer", None)),
        ("retry_retrieval", "insufficient_evidence", [], 1, ("strategy", None)),
        # refused for budget: finalised honestly
        ("retry_retrieval", "answered", ["HD FY2024"], 0, ("end", "partial")),
        ("retry_retrieval", "answered", [], 0, ("end", "answered")),
        ("retry_answer", "partial", [], 0, ("end", "partial")),
        ("retry_retrieval", "insufficient_evidence", ["all"], 0, ("end", "insufficient_evidence")),
        # nothing to fix in an answer that was never written
        ("retry_answer", "insufficient_evidence", [], 1, ("end", "insufficient_evidence")),
        # endings
        ("give_up", "answered", [], 1, ("end", "insufficient_evidence")),
        ("accept", "answered", [], 1, ("end", "answered")),
        ("accept", "partial", [], 1, ("end", "partial")),
        ("accept_partial", "answered", ["HD FY2024"], 1, ("end", "partial")),
        ("accept_partial", "answered", [], 1, ("end", "answered")),  # no stated gap
        ("accept", "insufficient_evidence", [], 1, ("end", "insufficient_evidence")),
    ],
)
def test_route_review(action, status, missing, left, expected):
    routing = route_review(status, [], _verdict(action, missing), retrievals_left=left,
                           answers_left=left)
    assert (routing.next, routing.status) == expected


def test_route_review_keeps_the_gap_and_the_feedback():
    verdict = _verdict("retry_retrieval", missing=["HD FY2024 capex"], covered=["WMT FY2024"])
    routing = route_review("answered", [], verdict, retrievals_left=0, answers_left=1)
    assert routing.covered == ["WMT FY2024"] and routing.missing == ["HD FY2024 capex"]
    assert routing.feedback == "fb" and routing.note == "retrieval retries exhausted; partial"
    # a gap the draft already stated (companies with no evidence) is enough
    routing = route_review("answered", ["HD"], _verdict("retry_answer"), retrievals_left=1,
                           answers_left=0)
    assert routing.status == "partial" and routing.missing == ["HD"]


def test_give_up_replaces_the_answer():
    routing = route_review("partial", [], _verdict("give_up", feedback="FY2015 is not covered"),
                           retrievals_left=1, answers_left=1)
    assert routing.answer == "The question cannot be answered from the course data: FY2015 is " \
                             "not covered"
    # an insufficient draft already says why: its text is kept
    routing = route_review("insufficient_evidence", [], _verdict("give_up"), retrievals_left=1,
                           answers_left=1)
    assert routing.status == "insufficient_evidence" and routing.answer is None


def test_verdict_schema_puts_the_decision_last():
    assert list(ReviewVerdict.model_fields)[-1] == "action"


# --- nodes ------------------------------------------------------------------

DRAFT = {"question": Q3, "evidence": NVDA, "knowledge": "K", "status": "answered",
         "missing": [], "attempts": []}


def test_check_retries_once_then_ends_insufficient():
    state = {**DRAFT, "answer": f"About 3.8x {REFS}."}
    out = check(state)
    assert out["next"] == "answer" and out["answer_retries"] == 1
    assert "3.8x (closest supported: 4.8x" in out["answer_feedback"]
    out = check({**state, "answer_retries": 1})
    assert out["next"] == "end" and out["status"] == "insufficient_evidence"
    assert out["answer"].startswith("The answer could not be verified: these figures")


def test_check_passes_a_verified_draft_to_the_reviewer():
    out = check({**DRAFT, "answer": f"About 4.8 times {REFS}."})
    assert out == {"next": "review", "review_log": ["check: figures and references verified"]}
    empty = {**DRAFT, "status": "insufficient_evidence", "answer": "None found."}
    assert check(empty, max_retrieval_retries=0)["next"] == "end"


def test_review_routes_the_verdict():
    state = {**DRAFT, "answer": "A", "retrieval_retries": 0, "answer_retries": 1}
    llm = FakeLLM(_verdict("retry_retrieval", feedback="call get_figures for FY2024"))
    out = review(state, llm=llm, system_prompt="S")
    assert out["next"] == "strategy" and out["retrieval_retries"] == 1
    assert out["feedback"] == "call get_figures for FY2024" and out["answer_feedback"] == ""
    assert "Retries left: retrieval 1, answer 0." in llm.prompts[0][1].content
    llm = FakeLLM(_verdict("retry_answer", missing=["FY2024"]))  # no answer retry left
    out = review(state, llm=llm, system_prompt="S")
    assert (out["next"], out["status"], out["missing"]) == ("end", "partial", ["FY2024"])
    assert out["review_log"] == ["review: retry_answer -> answer retries exhausted; partial"]
    out = review(DRAFT | {"answer": "A"}, llm=FakeLLM(_verdict("retry_answer")),
                 system_prompt="S")
    assert out["next"] == "answer" and out["answer_feedback"] == "fb"


def test_the_reviewer_sees_the_draft_not_the_results():
    state = {**DRAFT, "answer": "DRAFT", "missing": ["HD"], "round_results": ["RAW"]}
    message = build_review_message(state, retrievals_left=1, answers_left=0)
    assert "Status: answered\nNo evidence was found for: HD.\nDRAFT" in message
    assert "RAW" not in message
    prompt = build_review_prompt(MODULE_2_TOOLS)
    assert all(f"- {t.name}: " in prompt for t in MODULE_2_TOOLS)


def test_the_answer_message_carries_the_feedback():
    state = {"question": "q", "knowledge": "K"}
    assert "rejected" not in build_answer_message(state, [])
    message = build_answer_message({**state, "answer_feedback": "fix 3.8x"}, [])
    assert message.endswith("Your previous answer was rejected. Fix this:\nfix 3.8x")


# --- two pass ---------------------------------------------------------------

PASSAGES = [chunk(1), chunk(2)]
REF1, REF2 = PASSAGES[0].ref, PASSAGES[1].ref


def test_merge_risks_skips_reworded_duplicates_only_by_wording():
    first = [Risk(risk="Supplier dependence", ref=REF1)]
    additions = [Risk(risk="supplier  dependence", ref=REF2), Risk(risk="Lithium prices", ref=REF2)]
    assert [r.risk for r in merge_risks(first, additions)] == [
        "Supplier dependence", "Lithium prices"
    ]


def test_keep_shown_refs_drops_unknown_references():
    risks = [Risk(risk="a", ref=f"[{REF1}]"), Risk(risk="b", ref="TSLA FY2025 10-K Item 1A #9999")]
    kept, dropped = keep_shown_refs(risks, PASSAGES)
    assert [r.risk for r in kept] == ["a"] and [r.risk for r in dropped] == ["b"]


def test_two_pass_shows_a_the_passages_and_b_the_list():
    llm = FakeLLM(RiskList(risks=[Risk(risk="Supplier dependence", ref=REF1)]),
                  RiskList(risks=[Risk(risk="Lithium prices", ref=REF2),
                                  Risk(risk="Invented", ref="nowhere")]))
    result = two_pass_risks("battery cells", PASSAGES, llm=llm)
    assert [r.risk for r in result.kept] == ["Supplier dependence", "Lithium prices"]
    assert [r.risk for r in result.dropped] == ["Invented"]
    second = llm.prompts[1][1].content
    assert f"Risks already listed:\n- Supplier dependence [{REF1}]" in second
    assert "passage 1" in second and llm.prompts[0][0].content != llm.prompts[1][0].content


def test_build_reflecting_compiles_the_module_3_agent():
    from agentic_patterns.m3_reflection.graph import build_reflecting
    from tests.unit.llm_fakes import FAKE_TOOLS

    app = build_reflecting(FakeLLM(), FAKE_TOOLS, "strategy prompt")
    assert set(app.get_graph().nodes) >= {"analyse", "decline", "strategy", "execute",
                                          "evaluate", "answer", "check", "review"}
