"""M4 acceptance: the critic loop end-to-end with a mocked Coder and a real kernel.

These tests switch replanning off (`replan: False`) so that they describe the
retry loop on its own. Replanning is covered in test_replanning.py.

The Coder is mocked by scripting the code it "writes" (FakeLLM's CodeOutput
queue); everything else is the real graph.
"""
from pathlib import Path

from agent import prompts
from agent.models import CodeOutput, CriticVerdict, Plan
from agent.run import run_agent
from tests.fakes import FakeLLM, use_llm

FIXTURE = str(Path(__file__).parent / "fixtures" / "small.csv")

PLAN = Plan(steps=[
    "Compute total revenue per region as a table.",
    "Find the region with the highest total revenue.",
    "Report that region and its total revenue.",
])


def code(source: str, variable: str = "result") -> CodeOutput:
    return CodeOutput(code=source, result_variable=variable)


CRASH = code("result = len(df) // 0\nprint(result)")
SILENT = code("result = df.groupby('region')['revenue'].sum()")
STEP_1 = code("totals = df.groupby('region')['revenue'].sum()\nprint(totals.to_string())", "totals")
STEP_2 = code("top_region = totals.idxmax()\nprint(top_region)", "top_region")
STEP_3 = code("print(top_region, totals.max())", "top_region")


def run(tmp_path, codes, verdicts=None, config=None):
    llm = FakeLLM({"Plan": [PLAN], "CodeOutput": codes, "CriticVerdict": verdicts or []})
    events = []
    with use_llm(llm):
        final = run_agent(
            FIXTURE, "Which region has the highest revenue?", runs_dir=str(tmp_path),
            config={"llm_critic": False, "replan": False, **(config or {})},
            on_event=lambda node, delta: events.append(node),
        )
    return final, llm, events


def test_coder_fails_twice_then_succeeds(tmp_path):
    final, llm, events = run(tmp_path, [CRASH, SILENT, STEP_1, STEP_2, STEP_3])

    step_1 = [r for r in final["history"] if r["step_id"] == 1]
    assert [r["attempt"] for r in step_1] == [1, 2, 3]
    assert [r["critic_verdict"] for r in step_1] == ["retry", "retry", "pass"]
    assert "ZeroDivisionError" in step_1[0]["critic_feedback"]
    assert "printed nothing" in step_1[1]["critic_feedback"]
    assert all(r["critic_feedback"].startswith("[det]") for r in step_1)

    assert final["failed_steps"] == []
    assert len(final["history"]) == 5  # 3 attempts + steps 2 and 3
    assert final["history"][-1]["stdout"] == "South 500.0\n"
    assert events[:11] == ["profiler", "planner"] + ["coder", "sandbox", "critic"] * 3
    assert "3 attempts" in final["final_report"]

    # the retry prompt carries the previous code and the specific problem
    coder_prompts = llm.prompts_for("CodeOutput")
    assert "Fix this specific problem" not in coder_prompts[0]
    assert "Fix this specific problem; do not rewrite unrelated parts." in coder_prompts[1]
    assert CRASH.code in coder_prompts[1] and "ZeroDivisionError" in coder_prompts[1]
    assert SILENT.code in coder_prompts[2] and "printed nothing" in coder_prompts[2]
    assert CRASH.code not in coder_prompts[2]  # only the latest attempt is shown
    assert "Fix this specific problem" not in coder_prompts[3]  # step 2 starts fresh


def test_coder_always_fails_stops_after_three_attempts(tmp_path):
    final, llm, events = run(tmp_path, [CRASH] * 9)

    assert len(final["history"]) == 9
    for step_id in (1, 2, 3):
        attempts = [r for r in final["history"] if r["step_id"] == step_id]
        assert [r["attempt"] for r in attempts] == [1, 2, 3]
        assert all(r["critic_verdict"] == "retry" for r in attempts)
    assert final["failed_steps"] == [1, 2, 3]
    assert llm.structured["CodeOutput"] == []  # exactly 9 coder calls, no more
    assert events[-2:] == ["advance", "reporter"]

    report = final["final_report"]
    assert "**Step 1 failed**" in report and "**Step 3 failed**" in report
    assert "<details>" not in report  # no passing step, so no code section
    assert "(no step produced usable output)" in llm.prompts_for("report")[0]
    assert "Failed steps: step 1, step 2, step 3" in llm.prompts_for("report")[0]


def test_one_failed_step_does_not_stop_the_run(tmp_path):
    final, llm, _ = run(tmp_path, [STEP_1, CRASH, CRASH, CRASH, code("print(totals.idxmax(), totals.max())")])

    assert final["failed_steps"] == [2]
    assert [(r["step_id"], r["critic_verdict"]) for r in final["history"]] == [
        (1, "pass"), (2, "retry"), (2, "retry"), (2, "retry"), (3, "pass"),
    ]
    # the coder for step 3 is told step 2 failed, and is not shown it as a success
    last_prompt = llm.prompts_for("CodeOutput")[-1]
    assert prompts.CODER_FAILED_STEPS.format(steps="2").strip() in last_prompt
    assert "Step 2:" not in last_prompt
    report = final["final_report"]
    assert "**Step 2 failed**" in report and report.count("<details>") == 2


def test_llm_critic_retry_then_pass(tmp_path):
    wrong = code("totals = df.groupby('region')['revenue'].mean()\nprint(totals.to_string())", "totals")
    verdicts = [
        CriticVerdict(verdict="retry", reason="This is the mean, not the total.", fix_hint="Use sum()."),
        CriticVerdict(verdict="pass", reason="Totals per region.", fix_hint=""),
        CriticVerdict(verdict="pass", reason="ok", fix_hint=""),
        CriticVerdict(verdict="pass", reason="ok", fix_hint=""),
    ]
    final, llm, _ = run(tmp_path, [wrong, STEP_1, STEP_2, STEP_3], verdicts, config={"llm_critic": True})

    first, second = final["history"][0], final["history"][1]
    assert first["critic_verdict"] == "retry"
    assert first["critic_feedback"] == "[llm] This is the mean, not the total. Fix: Use sum()."
    assert second["critic_verdict"] == "pass" and second["attempt"] == 2
    assert second["critic_feedback"].startswith("[llm]")
    assert "Use sum()." in llm.prompts_for("CodeOutput")[1]
    assert final["failed_steps"] == []


def test_llm_replan_fails_the_step_immediately(tmp_path):
    verdicts = [CriticVerdict(verdict="replan", reason="Not possible.", fix_hint="")] + [
        CriticVerdict(verdict="pass", reason="ok", fix_hint="")
    ] * 2
    final, _, _ = run(tmp_path, [STEP_1, STEP_2, STEP_3], verdicts, config={"llm_critic": True})
    assert final["failed_steps"] == [1]
    assert [r["attempt"] for r in final["history"]] == [1, 1, 1]


def test_no_critic_config_passes_a_crash_first_try(tmp_path):
    final, _, _ = run(tmp_path, [CRASH, STEP_1, STEP_2], config={"critic": False})
    assert [r["attempt"] for r in final["history"]] == [1, 1, 1]
    assert all(r["critic_verdict"] == "pass" for r in final["history"])
    assert final["history"][0]["error"] is not None
    assert final["failed_steps"] == []


def test_empty_result_variable_is_caught_by_the_kernel_probe(tmp_path):
    empty = code("rows = df[df['region'] == 'Nowhere']\nprint(rows.to_string())", "rows")
    final, _, _ = run(tmp_path, [empty, STEP_1, STEP_2, STEP_3])
    first = final["history"][0]
    assert first["critic_verdict"] == "retry"
    assert "`rows` is an empty DataFrame" in first["critic_feedback"]
