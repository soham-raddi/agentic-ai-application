"""Grounding check tests. No LLM, no kernel."""
import pytest

from agent import grounding
from agent.grounding import extract_numbers, ungrounded_numbers
from agent.nodes.reporter import report_body, reporter_node
from tests.fakes import FakeLLM, use_llm

STDOUT = (
    "Embarked      Fare\n"
    "       C 59.954144\n"
    "       Q 13.276030\n"
    "       S 27.079812\n"
    "Total female passengers: 314\n"
    "Fraction survived: 0.7420382165605095\n"
    "Total sales: 1232846.75\n"
    "Profit change: -213.25\n"
)


def texts(found):
    return [n.text for n in found]


# -- extraction ----------------------------------------------------------------

def test_extracts_and_normalises_numbers():
    found = extract_numbers("Sales were $1,232,846.75, up 12.5% on 314 orders (0.5 each).")
    assert texts(found) == ["1,232,846.75", "12.5%", "314", "0.5"]
    assert [n.value for n in found] == [1232846.75, 12.5, 314.0, 0.5]
    assert [n.decimals for n in found] == [2, 1, 0, 1]
    assert [n.percent for n in found] == [False, True, False, False]


def test_extraction_details():
    assert texts(extract_numbers("2014, 2012, 2015")) == ["2014", "2012", "2015"]   # a list, not thousands
    assert texts(extract_numbers("ended at 0.742.")) == ["0.742"]                    # trailing full stop
    assert texts(extract_numbers("74.2 % and 5 %")) == ["74.2%", "5%"]         # spaced percent signs
    assert [n.value for n in extract_numbers("-213.25 and 1.5e+03")] == [213.25, 1500.0]
    assert texts(extract_numbers("Q4, step_2.png, v1.2 and item7")) == []            # inside identifiers


def test_step_tags_list_numbers_and_ordinals_are_not_data():
    report = (
        "1. South leads (step 3)\n"
        "2) See steps 2 and 4, and Step 5.\n"
        "The 3rd region is West."
    )
    assert extract_numbers(report, data_only=True) == []
    assert len(extract_numbers(report)) > 0  # they are numbers unless data_only is asked for


# -- matching ------------------------------------------------------------------

@pytest.mark.parametrize("claim", [
    "59.954144", "59.95", "60.0", "60",        # exact, 2 dp, 1 dp, whole number
    "13.28", "27.1",
    "314", "$314",
    "0.742", "0.74",
    "74.2%", "74%", "74.20 %",                  # percentage of a printed fraction
    "1,232,846.75", "1232846.8", "$1,232,847",  # commas and currency
    "213.25", "-213.25",                        # sign is ignored
])
def test_grounded(claim):
    assert ungrounded_numbers(f"The value is {claim} here.", [STDOUT]) == []


@pytest.mark.parametrize("claim", [
    "59.96",      # rounded the wrong way
    "61",
    "0.75",
    "75%",
    "315",
    "1,232,000",
    "42",
    "742",        # a fraction is not a whole number
])
def test_ungrounded(claim):
    assert ungrounded_numbers(f"The value is {claim} here.", [STDOUT]) == [claim]


def test_reports_each_offender_once_in_order():
    report = "Fare was 99.9 (step 2), then 99.9 again, versus 59.95 and 12345."
    assert ungrounded_numbers(report, [STDOUT]) == ["99.9", "12345"]


def test_numbers_from_the_question_are_allowed():
    report = "The top 3 ports are C, S and Q."
    assert ungrounded_numbers(report, [STDOUT]) == ["3"]
    assert ungrounded_numbers(report, [STDOUT, "What are the top 3 ports by fare?"]) == []


def test_no_sources_means_every_number_is_ungrounded():
    assert ungrounded_numbers("About 5 of them.", []) == ["5"]
    assert ungrounded_numbers("No figures at all.", []) == []


# -- reporter integration ---------------------------------------------------------

def report_with(llm, state):
    with use_llm(llm):
        return reporter_node(state)


def reporter_state(history=None):
    record = {
        "step_id": 1, "goal": "Mean fare per port.", "code": "print(1)", "stdout": STDOUT,
        "error": None, "charts": [], "critic_verdict": "pass", "critic_feedback": "[det] ok", "attempt": 1,
    }
    return {
        "question": "Which port had the highest average fare?", "plan": ["Mean fare per port."],
        "history": [record] if history is None else history, "failed_steps": [],
    }


GOOD = "## Answer\nPort C, at 59.95 (step 1)."
BAD = "## Answer\nPort C, at 61.20 (step 1)."


def test_grounded_report_is_not_regenerated():
    llm = FakeLLM({}, report=[GOOD])
    update = report_with(llm, reporter_state())
    assert update["ungrounded_numbers"] == []
    assert "Warning" not in update["final_report"]
    assert len(llm.calls) == 1


def test_ungrounded_report_is_regenerated_once_with_the_offenders():
    llm = FakeLLM({}, report=[BAD, GOOD])
    update = report_with(llm, reporter_state())
    assert update["ungrounded_numbers"] == []
    assert update["final_report"].startswith(GOOD)
    assert "Warning" not in update["final_report"]
    assert len(llm.calls) == 2
    retry_messages = llm.calls[1][1]
    assert retry_messages[-2] == ("ai", BAD)
    assert "61.20" in retry_messages[-1][1]


def test_still_ungrounded_after_regeneration_gets_a_warning():
    llm = FakeLLM({}, report=[BAD, "## Answer\nPort C, at 61.20 and 77 (step 1)."])
    update = report_with(llm, reporter_state())
    assert update["ungrounded_numbers"] == ["61.20", "77"]
    assert len(llm.calls) == 2  # regenerated once, not twice
    report = update["final_report"]
    assert grounding.warning(["61.20", "77"]) in report
    assert report.index("Warning: ungrounded numbers") < report.index("## Code")
    assert "61.20, 77" in report_body(report)


def test_failed_attempts_do_not_ground_numbers():
    failed = {
        "step_id": 1, "goal": "g", "code": "x", "stdout": "61.20", "error": None, "charts": [],
        "critic_verdict": "retry", "critic_feedback": "[llm] wrong", "attempt": 1,
    }
    llm = FakeLLM({}, report=[BAD, BAD])
    update = report_with(llm, reporter_state(history=[failed]))
    assert update["ungrounded_numbers"] == ["61.20"]
