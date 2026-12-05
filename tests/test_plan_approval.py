"""v2: human plan approval. Scripted LLM, real kernel."""
from pathlib import Path

import pytest

from agent.models import CodeOutput, Plan
from agent.nodes.sandbox_node import SANDBOXES
from agent.run import AgentRun, clean_plan
from tests.fakes import FakeLLM, use_llm

FIXTURE = str(Path(__file__).parent / "fixtures" / "small.csv")

PLAN = Plan(steps=[
    "Compute total revenue per region as a table.",
    "Find the region with the highest total revenue.",
    "Report that region and its total revenue.",
])
STEP_1 = CodeOutput(
    code="totals = df.groupby('region')['revenue'].sum()\nprint(totals.to_string())", result_variable="totals"
)
STEP_2 = CodeOutput(code="top_region = totals.idxmax()\nprint(top_region)", result_variable="top_region")
STEP_3 = CodeOutput(code="print(totals.idxmax(), totals.max())", result_variable="totals")


@pytest.fixture
def paused(tmp_path):
    """A run that has planned and is waiting for approval."""
    llm = FakeLLM({"Plan": [PLAN], "CodeOutput": [STEP_1, STEP_2, STEP_3]})
    events = []
    with use_llm(llm):
        run = AgentRun(
            FIXTURE, "Which region has the highest revenue?", config={"llm_critic": False},
            runs_dir=str(tmp_path), approve_plan=True,
        )
        state = run.start(lambda node, delta: events.append(node))
        yield run, state, llm, events
        run.close()


def test_run_pauses_after_planning(paused):
    run, state, llm, events = paused
    assert run.waiting_for_approval
    assert events == ["profiler", "planner"]
    assert state["plan"] == PLAN.steps
    assert state["history"] == [] and state["final_report"] is None
    assert llm.prompts_for("CodeOutput") == []  # no code has been written or run yet


def test_approving_the_plan_unchanged_finishes_the_run(paused):
    run, _, _, events = paused
    final = run.resume(on_event=lambda node, delta: events.append(node))
    assert not run.waiting_for_approval
    assert [r["goal"] for r in final["history"]] == PLAN.steps
    assert final["history"][-1]["stdout"] == "South 500.0\n"
    assert final["final_report"]
    assert events[2:5] == ["coder", "sandbox", "critic"] and events[-1] == "reporter"
    assert "__interrupt__" not in events


def test_an_edited_plan_is_the_one_that_runs(paused):
    run, _, llm, _ = paused
    edited = ["1. Compute total revenue per region.", "", "  2. Report the region with the highest total.  "]
    final = run.resume(edited)
    assert final["plan"] == ["Compute total revenue per region.", "Report the region with the highest total."]
    assert [r["goal"] for r in final["history"]] == final["plan"]
    assert len(llm.prompts_for("CodeOutput")) == 2  # two steps, not the planner's three
    assert "Report the region with the highest total." in llm.prompts_for("CodeOutput")[1]
    assert "1. Compute total revenue per region.\n2. Report the region" in llm.prompts_for("report")[0]


def test_an_invalid_edit_is_rejected_and_the_run_stays_paused(paused):
    run, state, _, _ = paused
    with pytest.raises(ValueError, match="between 1 and 6 steps; got 0"):
        run.resume(["", "   "])
    with pytest.raises(ValueError, match="got 7"):
        run.resume([f"step {i}" for i in range(7)])
    assert run.waiting_for_approval
    assert run.state()["plan"] == state["plan"]


def test_resume_only_works_while_waiting(paused):
    run, _, _, _ = paused
    run.resume()
    with pytest.raises(RuntimeError, match="not waiting"):
        run.resume()


def test_closing_a_paused_run_stops_its_kernel(tmp_path):
    with use_llm(FakeLLM({"Plan": [PLAN]})):
        run = AgentRun(FIXTURE, "q", runs_dir=str(tmp_path), approve_plan=True)
        run.start()
        kernel = run.sandbox._km
        assert run.run_id in SANDBOXES and kernel.is_alive()
        final = run.close()
    assert run.run_id not in SANDBOXES and not kernel.is_alive()
    assert final["final_report"] is None
    assert not (Path(final["run_dir"]) / "report.md").exists()


def test_without_approval_the_run_never_pauses(tmp_path):
    llm = FakeLLM({"Plan": [PLAN], "CodeOutput": [STEP_1, STEP_2, STEP_3]})
    with use_llm(llm):
        run = AgentRun(FIXTURE, "q", config={"llm_critic": False}, runs_dir=str(tmp_path))
        try:
            state = run.start()
            assert not run.waiting_for_approval
            assert state["final_report"]
        finally:
            run.close()


def test_clean_plan():
    assert clean_plan(["1. First", "2.Second", "  Third  ", "", "10. Tenth"]) == ["First", "Second", "Third", "Tenth"]
    # a full stop inside a sentence is not numbering
    assert clean_plan(["Compute the mean. Then print it."]) == ["Compute the mean. Then print it."]
    assert clean_plan(["Use the top 3. Report them."]) == ["Use the top 3. Report them."]
    with pytest.raises(ValueError):
        clean_plan([])


def test_plan_review_can_be_switched_between_questions(tmp_path):
    llm = FakeLLM(
        {"Plan": [PLAN, PLAN], "CodeOutput": [STEP_1, STEP_2, STEP_3, STEP_1, STEP_2, STEP_3]},
        report="## Answer\nSouth, 500.0 (step 3).",
    )
    with use_llm(llm):
        run = AgentRun(FIXTURE, "q1", config={"llm_critic": False}, runs_dir=str(tmp_path))
        try:
            run.start()
            assert not run.waiting_for_approval          # review off for the first question
            run.approve_plan = True
            run.ask("q2")
            assert run.waiting_for_approval              # switched on for the follow-up
            run.resume()
            assert len(run.turns) == 2
        finally:
            run.close()
