"""M3: the linear graph end-to-end with a scripted LLM and a real kernel."""
from pathlib import Path

import pytest
from pydantic import ValidationError

from agent import prompts
from agent.llm import structured_call
from agent.models import CodeOutput, Plan
from agent.nodes.coder import assigned_names, strip_fences, summarise_previous
from agent.nodes.profiler import profile_csv
from agent.run import run_agent
from tests.fakes import FakeLLM, use_llm

FIXTURE = str(Path(__file__).parent / "fixtures" / "small.csv")

PLAN = Plan(steps=[
    "Compute total revenue per region as a table.",
    "Draw a bar chart of total revenue per region.",
    "Report the region with the highest total revenue and its value.",
])
CODES = [
    CodeOutput(
        code="revenue_by_region = df.groupby('region')['revenue'].sum()\nprint(revenue_by_region.to_string())",
        result_variable="revenue_by_region",
    ),
    CodeOutput(
        code="```python\nrevenue_by_region.plot(kind='bar')\n"
             "plt.savefig(f'charts/step_{2}.png', bbox_inches='tight')\nplt.close()\nprint('chart saved')\n```",
        result_variable="revenue_by_region",
    ),
    CodeOutput(
        code="top_region = revenue_by_region.idxmax()\ntop_value = revenue_by_region.max()\nprint(top_region, top_value)",
        result_variable="top_region",
    ),
]
REPORT = "## Answer\nSouth has the highest revenue.\n\n## Supporting numbers\n- South: 500.0 (step 3)"


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    llm = FakeLLM({"Plan": [PLAN], "CodeOutput": list(CODES)}, report=REPORT)
    events = []
    with use_llm(llm):
        final = run_agent(
            FIXTURE, "Which region has the highest revenue?",
            config={"llm_critic": False},
            runs_dir=str(tmp_path_factory.mktemp("runs")),
            on_event=lambda node, delta: events.append(node),
        )
    return final, llm, events


def test_nodes_run_in_the_expected_order(run):
    _, _, events = run
    step = ["coder", "sandbox", "critic"]
    assert events == ["profiler", "planner"] + step + ["advance"] + step + ["advance"] + step + ["advance", "reporter"]


def test_history_has_one_passing_record_per_step(run):
    final, _, _ = run
    history = final["history"]
    assert [r["step_id"] for r in history] == [1, 2, 3]
    assert all(r["critic_verdict"] == "pass" and r["attempt"] == 1 for r in history)
    assert all(r["critic_feedback"].startswith("[det]") for r in history)
    assert [r["goal"] for r in history] == PLAN.steps
    assert history[2]["stdout"] == "South 500.0\n"
    assert history[2]["error"] is None
    assert final["failed_steps"] == []


def test_variables_persist_across_steps_and_chart_is_captured(run):
    final, _, _ = run
    chart_step = final["history"][1]
    assert chart_step["error"] is None  # used revenue_by_region from step 1
    assert [Path(p).name for p in chart_step["charts"]] == ["step_2.png"]
    assert (Path(final["run_dir"]) / "charts" / "step_2.png").is_file()


def test_report_contains_body_charts_and_exact_code(run):
    final, _, _ = run
    report = final["final_report"]
    assert report.startswith(REPORT)
    assert "![Step 2 chart](charts/step_2.png)" in report
    assert report.count("<details>") == 3
    assert "top_region = revenue_by_region.idxmax()" in report
    assert "South 500.0" in report
    assert "```python\n```python" not in report  # fences from the model were stripped
    assert (Path(final["run_dir"]) / "report.md").read_text(encoding="utf-8") == report


def test_coder_sees_previous_steps_and_reporter_sees_outputs(run):
    _, llm, _ = run
    coder_prompts = llm.prompts_for("CodeOutput")
    assert prompts.NO_PREVIOUS_STEPS in coder_prompts[0]
    assert "step_id = 3" in coder_prompts[2]
    assert "Variables created: revenue_by_region" in coder_prompts[2]
    assert "South    500.0" in coder_prompts[2]
    assert "Fix this specific problem" not in coder_prompts[2]
    planner_prompt = llm.prompts_for("Plan")[0]
    assert '"order_date": string' in planner_prompt and "dates 2024-01-05 to 2024-06-30" in planner_prompt
    assert "South 500.0" in llm.prompts_for("report")[0]


def test_missing_csv_raises_before_any_work(tmp_path):
    with pytest.raises(FileNotFoundError):
        run_agent(str(tmp_path / "nope.csv"), "q", runs_dir=str(tmp_path))


# -- unit tests for the helpers ------------------------------------------------

def test_plan_must_have_three_to_six_steps():
    with pytest.raises(ValidationError):
        Plan(steps=["only", "two"])
    with pytest.raises(ValidationError):
        Plan(steps=[str(i) for i in range(7)])


def test_structured_call_retries_malformed_output():
    try:
        Plan(steps=[])
    except ValidationError as exc:
        bad = exc
    llm = FakeLLM({"Plan": [bad, None, PLAN]})
    assert structured_call(llm, Plan, [("human", "x")]) is PLAN
    assert len(llm.calls) == 3


def test_structured_call_gives_up_and_does_not_swallow_other_errors():
    with pytest.raises(RuntimeError, match="valid Plan after 3 attempts"):
        structured_call(FakeLLM({"Plan": [None, None, None]}), Plan, [("human", "x")])
    with pytest.raises(ConnectionError):
        structured_call(FakeLLM({"Plan": [ConnectionError("down"), PLAN]}), Plan, [("human", "x")])


def test_assigned_names_and_strip_fences():
    code = "a = 1\nb, (c, d) = 1, (2, 3)\na += 1\nfor i in range(3):\n    inner = i\ne: int = 5"
    assert assigned_names(code) == ["a", "b", "c", "d", "e"]
    assert assigned_names("def broken(:") == []
    assert strip_fences("```python\nx = 1\n```") == "x = 1"
    assert strip_fences("x = 1") == "x = 1"


def test_previous_step_summary_truncates_long_stdout():
    record = {
        "step_id": 1, "goal": "g", "code": "big = 1", "stdout": "x" * 5000, "error": None,
        "charts": [], "critic_verdict": "pass", "critic_feedback": "", "attempt": 1,
    }
    summary = summarise_previous([record])
    cap = prompts.STDOUT_SUMMARY_MAX_CHARS
    assert "x" * cap in summary and "x" * (cap + 1) not in summary
    assert f"[truncated, {5000 - cap} more characters]" in summary


def test_format_profile_limits_sample_rows_and_long_cells():
    profile = {
        "columns": [{"name": "name"}],
        "sample_rows": [{"name": "A" * 100, "n": i} for i in range(5)],
    }
    full = prompts.format_profile(profile)
    assert full.count('"n":') == 5
    assert "A" * prompts.SAMPLE_CELL_MAX_CHARS + "..." in full
    assert "A" * (prompts.SAMPLE_CELL_MAX_CHARS + 1) not in full
    assert prompts.format_profile(profile, max_sample_rows=2).count('"n":') == 2
    assert profile["sample_rows"][0]["name"] == "A" * 100  # the profile itself is untouched


def test_format_profile_handles_minimal_profile():
    text = prompts.format_profile(profile_csv(FIXTURE, minimal=True))
    assert text.splitlines()[:3] == ["Columns:", '- "id"', '- "region"']
