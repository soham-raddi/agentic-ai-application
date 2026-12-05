"""Critic unit tests: layer 1 rules, layer selection and feedback prefixes. No LLM."""
from pathlib import Path

import pytest

from agent.graph import advance_node, route_after_advance, route_after_critic
from agent.models import CriticVerdict
from agent.nodes.critic import deterministic_check, judge, unknown_columns
from agent.nodes.profiler import profile_csv
from tests.fakes import FakeLLM, use_llm

FIXTURE = str(Path(__file__).parent / "fixtures" / "small.csv")
PROFILE = profile_csv(FIXTURE)
GOOD_CODE = "totals = df.groupby('region')['revenue'].sum()\nprint(totals.to_string())"


def judge_with(llm, state):
    with use_llm(llm):
        return judge(state)


def make_state(goal="Compute total revenue per region as a table.", config=None, history=None, **draft):
    base = {
        "code": GOOD_CODE, "result_variable": "totals", "stdout": "East 0.0\nSouth 500.0\n",
        "error": None, "charts": [], "timed_out": False,
        "result_info": {"exists": True, "type": "Series", "empty": False, "all_nan": False, "mins": {}},
    }
    base.update(draft)
    return {
        "question": "q", "profile": PROFILE, "plan": [goal, "second step"], "current_step": 0,
        "history": history or [], "retry_count": 0, "failed_steps": [], "config": config or {},
        "draft": base,
    }


# -- layer 1 -------------------------------------------------------------------

def test_clean_attempt_passes():
    assert deterministic_check(make_state()) is None


def test_execution_error_and_timeout():
    assert "ZeroDivisionError" in deterministic_check(make_state(error="ZeroDivisionError: division by zero", stdout=""))
    problem = deterministic_check(make_state(error="TimeoutError: execution exceeded 30 s", timed_out=True))
    assert problem.startswith("The code timed out")


@pytest.mark.parametrize("stdout", ["", "  \n\n"])
def test_empty_stdout(stdout):
    assert "printed nothing" in deterministic_check(make_state(stdout=stdout))


def test_empty_and_all_nan_result_variable():
    empty = make_state(result_info={"exists": True, "type": "DataFrame", "empty": True, "all_nan": False})
    assert "empty DataFrame" in deterministic_check(empty)
    nan = make_state(result_info={"exists": True, "type": "Series", "empty": False, "all_nan": True})
    assert "only NaN" in deterministic_check(nan)


def test_missing_result_variable_is_not_a_failure():
    assert deterministic_check(make_state(result_info={"exists": False})) is None
    assert deterministic_check(make_state(result_info={})) is None


def test_unknown_column_lists_valid_columns():
    problem = deterministic_check(make_state(code="x = df['Revenue'].sum() + df.sales.sum()\nprint(x)"))
    assert "'Revenue', 'sales'" in problem
    assert "Valid columns are: 'id', 'region', 'revenue'" in problem


def test_unknown_columns_helper():
    known = {"region", "revenue"}
    assert unknown_columns("df[['region', 'nope']]", known) == ["nope"]
    assert unknown_columns("df.groupby('zzz')['revenue'].sum()", known) == []  # only df[...] / df.col are checked
    assert unknown_columns("df.head(); df.shape; df.loc[0]", known) == []      # real DataFrame attributes
    assert unknown_columns("other['nope']", known) == []                        # not df
    assert unknown_columns("df['year'] = 1\nprint(df['year'])", known) == []    # created in this code
    assert unknown_columns("def broken(:", known) == []


def test_column_created_by_an_earlier_passed_step_is_known():
    earlier = {
        "step_id": 1, "goal": "g", "code": "df['year'] = 2024", "stdout": "ok", "error": None,
        "charts": [], "critic_verdict": "pass", "critic_feedback": "", "attempt": 1,
    }
    code = "print(df['year'].max())"
    assert deterministic_check(make_state(code=code, history=[earlier])) is None
    failed = dict(earlier, critic_verdict="retry")
    assert "'year'" in deterministic_check(make_state(code=code, history=[failed]))


def test_minimal_profile_still_checks_columns():
    state = make_state(code="print(df['nope'])")
    state["profile"] = profile_csv(FIXTURE, minimal=True)
    assert "'nope'" in deterministic_check(state)


def test_percentage_over_100():
    assert "above 100 (250.5%)" in deterministic_check(make_state(stdout="Share of revenue: 250.5%"))
    assert deterministic_check(make_state(stdout="Share: 100.0%\nOther: 62 %")) is None
    assert deterministic_check(make_state(stdout="1,250%")) is not None
    # steps that measure a change may legitimately exceed 100 %
    growth = make_state(goal="Compute the percentage change in revenue by region.", stdout="North 250.5%")
    assert deterministic_check(growth) is None


def test_negative_value_in_non_negative_column():
    info = {"exists": True, "type": "Series", "empty": False, "all_nan": False, "mins": {"revenue": -5.0}}
    assert "negative value (-5) in column 'revenue'" in deterministic_check(make_state(result_info=info))
    # a column the profile knows nothing about is ignored
    other = dict(info, mins={"something_else": -5.0})
    assert deterministic_check(make_state(result_info=other)) is None
    # a difference of non-negative values may be negative
    diff = make_state(goal="Compute the difference in revenue between regions.", result_info=info)
    assert deterministic_check(diff) is None


# -- layer selection and prefixes ---------------------------------------------

def verdict(kind, reason="because", hint=""):
    return CriticVerdict(verdict=kind, reason=reason, fix_hint=hint)


def test_layer_1_failure_never_reaches_the_llm():
    llm = FakeLLM({"CriticVerdict": [verdict("pass")]})
    result = judge_with(llm, make_state(stdout=""))
    assert result[0] == "retry" and result[1].startswith("[det] ")
    assert llm.calls == []


def test_llm_layer_runs_after_layer_1_passes():
    llm = FakeLLM({"CriticVerdict": [verdict("pass", "Shows totals per region.")]})
    assert judge_with(llm, make_state()) == ("pass", "[llm] Shows totals per region.")
    prompt = llm.prompts_for("CriticVerdict")[0]
    assert "Compute total revenue per region" in prompt and "South 500.0" in prompt

    llm = FakeLLM({"CriticVerdict": [verdict("retry", "Shows the mean, not the total.", "Use sum().")]})
    assert judge_with(llm, make_state()) == ("retry", "[llm] Shows the mean, not the total. Fix: Use sum().")

    llm = FakeLLM({"CriticVerdict": [verdict("replan", "No such data.")]})
    assert judge_with(llm, make_state())[0] == "replan"


def test_llm_critic_flag_off_uses_layer_1_only():
    llm = FakeLLM({"CriticVerdict": [verdict("retry")]})
    assert judge_with(llm, make_state(config={"llm_critic": False})) == ("pass", "[det] passed deterministic checks")
    assert llm.calls == []


def test_critic_disabled_passes_even_a_crash():
    state = make_state(config={"critic": False}, error="boom", stdout="")
    assert judge_with(None, state) == ("pass", "[det] critic disabled")


def test_unavailable_llm_critic_does_not_fail_the_step():
    llm = FakeLLM({"CriticVerdict": [None, None, None]})
    result = judge_with(llm, make_state())
    assert result[0] == "pass" and result[1].startswith("[det] ") and "unavailable" in result[1]


# -- routing ---------------------------------------------------------------------

def routed(verdict_kind, retry_count, current_step=0, config=None):
    return {
        "plan": ["a", "b"], "current_step": current_step, "retry_count": retry_count,
        "failed_steps": [], "config": config or {},
        "history": [{"step_id": current_step + 1, "critic_verdict": verdict_kind}],
    }


def test_route_after_critic():
    assert route_after_critic(routed("pass", 1)) == "advance"
    assert route_after_critic(routed("retry", 1)) == "coder"
    assert route_after_critic(routed("retry", 2)) == "coder"
    # a failed step (retries exhausted, or a "replan" verdict) goes back to the planner...
    assert route_after_critic(routed("retry", 3)) == "planner"
    assert route_after_critic(routed("replan", 1)) == "planner"
    # ...but only once per run, and only if replanning is on
    again = dict(routed("retry", 3), replan_count=1)
    assert route_after_critic(again) == "advance"
    assert route_after_critic(routed("retry", 3, config={"replan": False})) == "advance"
    assert route_after_critic(routed("replan", 1, config={"replan": False})) == "advance"


def test_advance_marks_failed_steps_and_resets_counters():
    passed = advance_node(routed("pass", 2))
    assert passed == {"current_step": 1, "retry_count": 0, "draft": {}}
    failed = advance_node(routed("retry", 3, current_step=1))
    assert failed["failed_steps"] == [2] and failed["current_step"] == 2


def test_route_after_advance():
    assert route_after_advance({"plan": ["a", "b"], "current_step": 1}) == "coder"
    assert route_after_advance({"plan": ["a", "b"], "current_step": 2}) == "reporter"


def test_llm_critic_is_shown_the_earlier_passed_steps():
    from agent import prompts

    earlier = {
        "step_id": 1, "goal": "Find the wettest month.", "code": "wettest = 3\nprint('month', wettest)",
        "stdout": "month 3 total 240.0\n", "error": None, "charts": [],
        "critic_verdict": "pass", "critic_feedback": "[llm] ok", "attempt": 1,
    }
    rejected = dict(earlier, step_id=1, stdout="month 9 total 1.0\n", critic_verdict="retry")
    state = make_state(goal="Report the wettest month.", history=[rejected, earlier], stdout="Wettest month: 2\n")
    llm = FakeLLM({"CriticVerdict": [verdict("retry", "Contradicts step 1, which showed month 3.", "Use the month column.")]})

    assert judge_with(llm, state) == (
        "retry", "[llm] Contradicts step 1, which showed month 3. Fix: Use the month column.",
    )
    system, prompt = [m[1] for m in llm.calls[0][1]]
    assert "contradicts" in system
    assert "Earlier steps that passed:\nStep 1: Find the wettest month." in prompt
    assert "month 3 total 240.0" in prompt and "Variables created: wettest" in prompt
    assert "month 9" not in prompt                    # a rejected attempt is not shown
    assert prompt.index("Earlier steps") < prompt.index("Step goal: Report the wettest month.")

    first_step = FakeLLM({"CriticVerdict": [verdict("pass")]})
    judge_with(first_step, make_state())
    assert prompts.NO_PREVIOUS_STEPS in first_step.prompts_for("CriticVerdict")[0]
