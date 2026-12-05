"""v2: replanning after a failed step. Scripted LLM, real kernel."""
from pathlib import Path

from agent.models import CodeOutput, CriticVerdict, Plan, RevisedPlan
from agent.run import AgentRun, run_agent
from tests.fakes import FakeLLM, use_llm

FIXTURE = str(Path(__file__).parent / "fixtures" / "small.csv")
QUESTION = "Which region has the highest revenue?"

PLAN = Plan(steps=[
    "Compute total revenue per region as a table.",
    "Find the region with the highest total revenue using the profit column.",
    "Report that region and its total revenue.",
])
REVISED = RevisedPlan(steps=[
    "Find the region with the highest total revenue from the totals table.",
    "Report that region and its total revenue.",
])


def code(source: str, variable: str = "result") -> CodeOutput:
    return CodeOutput(code=source, result_variable=variable)


CRASH = code("result = len(df) // 0\nprint(result)")
STEP_1 = code("totals = df.groupby('region')['revenue'].sum()\nprint(totals.to_string())", "totals")
STEP_2 = code("top_region = totals.idxmax()\nprint(top_region)", "top_region")
STEP_3 = code("print(top_region, totals.max())", "top_region")
PASS = CriticVerdict(verdict="pass", reason="ok", fix_hint="")


def run(tmp_path, codes, revised, verdicts=None, llm_critic=False):
    llm = FakeLLM({
        "Plan": [PLAN], "RevisedPlan": revised, "CodeOutput": codes, "CriticVerdict": verdicts or [],
    })
    events = []
    with use_llm(llm):
        final = run_agent(
            FIXTURE, QUESTION, config={"llm_critic": llm_critic}, runs_dir=str(tmp_path),
            on_event=lambda node, delta: events.append(node),
        )
    return final, llm, events


def test_exhausted_retries_trigger_a_replan_that_succeeds(tmp_path):
    final, llm, events = run(tmp_path, [STEP_1, CRASH, CRASH, CRASH, STEP_2, STEP_3], [REVISED])

    assert final["replan_count"] == 1
    assert final["failed_steps"] == []
    assert final["plan"] == [PLAN.steps[0]] + REVISED.steps   # the passed step is kept
    assert [(r["step_id"], r["attempt"], r["critic_verdict"]) for r in final["history"]] == [
        (1, 1, "pass"),
        (2, 1, "retry"), (2, 2, "retry"), (2, 3, "retry"),    # old step 2, three attempts
        (2, 1, "pass"),                                       # new step 2, counted from 1 again
        (3, 1, "pass"),
    ]
    assert final["history"][3]["goal"] == PLAN.steps[1]
    assert final["history"][4]["goal"] == REVISED.steps[0]
    assert final["history"][-1]["stdout"] == "South 500.0\n"
    assert events.count("planner") == 2
    # after the third failed attempt the graph goes to the planner, not to advance
    third_fail = [i for i, e in enumerate(events) if e == "critic"][3]
    assert events[third_fail + 1: third_fail + 3] == ["planner", "coder"]


def test_replan_prompt_carries_the_failure_and_the_completed_work(tmp_path):
    _, llm, _ = run(tmp_path, [STEP_1, CRASH, CRASH, CRASH, STEP_2, STEP_3], [REVISED])
    system, prompt = llm.calls[[name for name, _ in llm.calls].index("RevisedPlan")][1]
    system, prompt = system[1], prompt[1]

    assert "Write at most 5 steps" in system                   # 6, minus the 1 step kept
    assert f"Question: {QUESTION}" in prompt
    assert "Step 1: Compute total revenue per region as a table." in prompt
    assert "South    500.0" in prompt and "Variables created: totals" in prompt
    assert f"The step that failed (step 2): {PLAN.steps[1]}" in prompt
    assert "Attempts made: 3" in prompt
    assert "ZeroDivisionError" in prompt
    assert f"- {PLAN.steps[2]}" in prompt                      # the discarded later step
    # the first coder call after the replan starts fresh: no "fix your previous code"
    coder_prompts = llm.prompts_for("CodeOutput")
    assert "Fix this specific problem" in coder_prompts[3]
    assert "Fix this specific problem" not in coder_prompts[4]
    assert REVISED.steps[0] in coder_prompts[4]


def test_a_replan_verdict_goes_to_the_planner_without_using_up_retries(tmp_path):
    verdicts = [PASS, CriticVerdict(verdict="replan", reason="There is no profit column.", fix_hint=""), PASS, PASS]
    final, llm, _ = run(tmp_path, [STEP_1, STEP_2, STEP_2, STEP_3], [REVISED], verdicts, llm_critic=True)

    assert final["replan_count"] == 1 and final["failed_steps"] == []
    assert [(r["step_id"], r["attempt"], r["critic_verdict"]) for r in final["history"]] == [
        (1, 1, "pass"), (2, 1, "replan"), (2, 1, "pass"), (3, 1, "pass"),
    ]
    assert "There is no profit column." in llm.prompts_for("RevisedPlan")[0]
    assert "Attempts made: 1" in llm.prompts_for("RevisedPlan")[0]


def test_only_one_replan_per_run(tmp_path):
    # the revised step fails too: no second replan, the step is marked failed and the run goes on
    final, llm, events = run(
        tmp_path, [STEP_1] + [CRASH] * 6 + [code("print(totals.idxmax(), totals.max())")], [REVISED]
    )
    assert final["replan_count"] == 1
    assert llm.structured["RevisedPlan"] == [] and events.count("planner") == 2
    assert final["failed_steps"] == [2]
    assert [r["step_id"] for r in final["history"]] == [1, 2, 2, 2, 2, 2, 2, 3]
    assert "**Step 2 failed**" in final["final_report"]
    assert final["history"][-1]["critic_verdict"] == "pass"


def test_first_step_can_be_replanned_and_long_revisions_are_trimmed(tmp_path):
    long_revision = RevisedPlan(steps=["Compute total revenue per region."] + [f"Extra step {i}." for i in range(5)])
    llm = FakeLLM({"Plan": [PLAN], "RevisedPlan": [long_revision], "CodeOutput": [CRASH] * 3 + [STEP_1] * 6})
    with use_llm(llm):
        final = run_agent(FIXTURE, QUESTION, config={"llm_critic": False}, runs_dir=str(tmp_path))
    assert final["plan"] == long_revision.steps                # nothing kept, so all 6 fit
    assert "Steps completed so far:\n(none yet" in llm.prompts_for("RevisedPlan")[0]

    # with 2 steps already done, only 4 new ones fit in a 6-step plan
    llm = FakeLLM({
        "Plan": [PLAN], "RevisedPlan": [long_revision],
        "CodeOutput": [STEP_1, STEP_2] + [CRASH] * 3 + [STEP_3] * 4,
    })
    with use_llm(llm):
        final = run_agent(FIXTURE, QUESTION, config={"llm_critic": False}, runs_dir=str(tmp_path))
    assert final["plan"] == PLAN.steps[:2] + long_revision.steps[:4]
    assert len(final["plan"]) == 6


def test_replanning_can_be_switched_off(tmp_path):
    last = code("print(totals.idxmax(), totals.max())")  # does not need the failed step's variable
    llm = FakeLLM({"Plan": [PLAN], "CodeOutput": [STEP_1, CRASH, CRASH, CRASH, last]})
    with use_llm(llm):
        final = run_agent(
            FIXTURE, QUESTION, config={"llm_critic": False, "replan": False}, runs_dir=str(tmp_path)
        )
    assert final["replan_count"] == 0 and final["failed_steps"] == [2]
    assert final["plan"] == PLAN.steps


def test_a_revised_plan_also_waits_for_approval(tmp_path):
    llm = FakeLLM({
        "Plan": [PLAN], "RevisedPlan": [REVISED],
        "CodeOutput": [STEP_1, CRASH, CRASH, CRASH, STEP_2, STEP_3],
    })
    with use_llm(llm):
        run_ = AgentRun(FIXTURE, QUESTION, config={"llm_critic": False}, runs_dir=str(tmp_path), approve_plan=True)
        try:
            run_.start()
            assert run_.waiting_for_approval                    # first pause: the original plan
            state = run_.resume()
            assert run_.waiting_for_approval                    # second pause: the revised plan
            assert state["replan_count"] == 1 and state["current_step"] == 1
            assert state["plan"] == [PLAN.steps[0]] + REVISED.steps
            assert state["final_report"] is None
            final = run_.resume()
            assert not run_.waiting_for_approval
            assert final["failed_steps"] == [] and final["final_report"]
        finally:
            run_.close()


def test_step_labels_written_by_the_model_are_removed():
    from agent.nodes.planner import tidy_step

    assert tidy_step("Step 3: Draw the chart.") == "Draw the chart."
    assert tidy_step("  step 12:Report it ") == "Report it"
    assert tidy_step("Draw the chart: bars per month.") == "Draw the chart: bars per month."
    assert tidy_step("Step one: keep this") == "Step one: keep this"
