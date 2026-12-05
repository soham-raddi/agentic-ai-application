"""UI tests: drive the Streamlit page headlessly with a scripted LLM (no network)."""
import shutil
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from agent.models import CodeOutput, CriticVerdict, Plan  # noqa: E402
from agent.nodes.sandbox_node import SANDBOXES  # noqa: E402
from tests.fakes import FakeLLM  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py")
QUESTION = "Were there more male or female passengers?"
PLAN = ["Count passengers by sex.", "Chart the counts.", "Report the larger group."]
PASS = CriticVerdict(verdict="pass", reason="ok", fix_hint="")


def scripted_llm() -> FakeLLM:
    return FakeLLM(
        {
            "Plan": [Plan(steps=PLAN)],
            "CodeOutput": [
                CodeOutput(code="counts = df['Sex'].value_counts()\nprint(counts.to_string())", result_variable="counts"),
                CodeOutput(code="broken = len(df) // 0", result_variable="broken"),
                CodeOutput(
                    code="counts.plot(kind='bar')\nplt.savefig(f'charts/step_{2}.png', bbox_inches='tight')\n"
                         "plt.close()\nprint('chart saved')",
                    result_variable="counts",
                ),
                CodeOutput(code="print(counts.idxmax(), counts.max())", result_variable="counts"),
            ],
            "CriticVerdict": [PASS, PASS, PASS],
        },
        report="## Answer\nThere were more male passengers: 577 (step 3).",
    )


@pytest.fixture
def app(monkeypatch):
    """The page with a scripted LLM. Removes the run folders it creates."""
    llm = scripted_llm()
    monkeypatch.setattr("agent.llm.get_llm", lambda: llm)
    at = AppTest.from_file(APP, default_timeout=180).run()
    yield at, llm
    for key in ("run", "result"):
        if key in at.session_state:
            item = at.session_state[key]
            run_dir = item["run_dir"] if isinstance(item, dict) else item.run_dir
            if key == "run":
                item.close()
            shutil.rmtree(run_dir, ignore_errors=True)


def ask(at, review_plan: bool):
    at.selectbox[0].select("titanic.csv").run()
    at.text_area[0].input(QUESTION).run()
    if not review_plan:
        at.checkbox[0].uncheck().run()
    return at.button[0].click().run()


def test_validation_messages_without_running_anything():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert at.checkbox[0].value is True  # plan review is on by default
    at.button[0].click().run()
    assert "Upload a CSV" in at.error[0].value

    at.selectbox[0].select("titanic.csv").run()
    at.button[0].click().run()
    assert at.error[0].value == "Enter a question."


def test_runs_straight_through_when_plan_review_is_off(app):
    at, _ = app
    ask(at, review_plan=False)

    assert not at.exception and not at.error
    page = "\n".join(m.value for m in at.markdown)
    assert "There were more male passengers: 577 (step 3)." in page
    assert "**Critic**: step 2, attempt 1: retry requested" in page   # progress was streamed
    assert "**Attempt 2**" in page                                       # both attempts are shown

    assert [e.label for e in at.expander] == [
        "Step 1: Count passengers by sex. (passed, 1 attempt)",
        "Step 2: Chart the counts. (passed, 2 attempts)",
        "Step 3: Report the larger group. (passed, 1 attempt)",
    ]
    code_blocks = [c.value for c in at.code]
    assert "broken = len(df) // 0" in code_blocks
    assert "male 577" in code_blocks
    assert any("Critic verdict: retry. [det]" in c.value for c in at.caption)
    result = at.session_state["result"]
    assert (Path(result["run_dir"]) / "charts" / "step_2.png").is_file()
    # the run stays open for follow-ups until the session is ended
    assert result["run_id"] in SANDBOXES
    assert [b.label for b in at.button] == ["Run", "Ask", "End session"]
    at.button[2].click().run()
    assert "run" not in at.session_state and result["run_id"] not in SANDBOXES
    assert [b.label for b in at.button] == ["Run"]
    assert "result" in at.session_state  # the answer is still on the page


def test_plan_review_pauses_then_runs_the_edited_plan(app):
    at, llm = app
    ask(at, review_plan=True)

    # paused: the plan is shown for editing and nothing has run yet
    assert not at.exception and not at.error
    assert "result" not in at.session_state
    assert at.text_area[1].value == "\n".join(PLAN)
    assert [b.label for b in at.button] == ["Run", "Approve and run", "Cancel"]
    assert llm.prompts_for("CodeOutput") == []

    # an empty plan is refused and the run stays paused
    at.text_area[1].input("   ").run()
    at.button[1].click().run()
    assert "between 1 and 6 steps" in at.error[0].value
    assert "run" in at.session_state

    # reword the last step, then approve
    edited = PLAN[:2] + ["Report which sex had more passengers and the count."]
    at.text_area[1].input("\n".join(edited)).run()
    at.button[1].click().run()

    assert not at.exception and not at.error
    assert not at.session_state["run"].waiting_for_approval
    result = at.session_state["result"]
    assert result["plan"] == edited
    assert [e.label for e in at.expander][2] == (
        "Step 3: Report which sex had more passengers and the count. (passed, 1 attempt)"
    )
    assert "There were more male passengers: 577 (step 3)." in "\n".join(m.value for m in at.markdown)
    assert [b.label for b in at.button] == ["Run", "Ask", "End session"]


def test_cancel_discards_the_paused_run(app):
    at, llm = app
    ask(at, review_plan=True)
    run = at.session_state["run"]
    kernel = run.sandbox._km
    at.button[2].click().run()

    assert "run" not in at.session_state and "result" not in at.session_state
    assert not kernel.is_alive() and run.run_id not in SANDBOXES
    assert [b.label for b in at.button] == ["Run"]
    assert llm.prompts_for("CodeOutput") == []
    shutil.rmtree(run.run_dir, ignore_errors=True)


def test_a_revised_plan_is_shown_for_review_with_the_reason(monkeypatch):
    from agent.models import RevisedPlan

    crash = CodeOutput(code="broken = len(df) // 0", result_variable="broken")
    llm = FakeLLM(
        {
            "Plan": [Plan(steps=PLAN)],
            "RevisedPlan": [RevisedPlan(steps=["Print the counts again.", "Report the larger group."])],
            "CodeOutput": [
                CodeOutput(code="counts = df['Sex'].value_counts()\nprint(counts.to_string())", result_variable="counts"),
                crash, crash, crash,
                CodeOutput(code="print(counts.to_string())", result_variable="counts"),
                CodeOutput(code="print(counts.idxmax(), counts.max())", result_variable="counts"),
            ],
            "CriticVerdict": [PASS, PASS, PASS],
        },
        report="## Answer\nThere were more male passengers: 577 (step 3).",
    )
    monkeypatch.setattr("agent.llm.get_llm", lambda: llm)
    at = AppTest.from_file(APP, default_timeout=180).run()
    try:
        ask(at, review_plan=True)
        at.button[1].click().run()                      # approve the original plan

        # step 2 failed three times, so the page is back on the review screen
        assert not at.exception and "run" in at.session_state
        assert at.subheader[0].value == "Review the revised plan"
        assert "Step 2 failed (Chart the counts.)" in at.warning[0].value
        assert "ZeroDivisionError" in at.warning[0].value
        assert "Already completed:\n1. Count passengers by sex." in "\n".join(m.value for m in at.markdown)
        assert at.text_area[1].value == "Print the counts again.\nReport the larger group."

        at.button[1].click().run()                      # approve the revised plan
        assert not at.exception and not at.error
        result = at.session_state["result"]
        assert result["plan"] == [PLAN[0], "Print the counts again.", "Report the larger group."]
        assert result["failed_steps"] == [] and result["replan_count"] == 1
        assert [e.label for e in at.expander][1] == "Step 2: Print the counts again. (passed, 4 attempts)"
        assert any("Earlier plan, replaced after it failed: Chart the counts." in c.value for c in at.caption)
    finally:
        for key in ("run", "result"):
            if key in at.session_state:
                item = at.session_state[key]
                if key == "run":
                    item.close()
                shutil.rmtree(item["run_dir"] if isinstance(item, dict) else item.run_dir, ignore_errors=True)


def test_follow_up_question_on_the_page(monkeypatch):
    counts = CodeOutput(code="counts = df['Sex'].value_counts()\nprint(counts.to_string())", result_variable="counts")
    show = CodeOutput(code="print(counts.to_string())", result_variable="counts")
    top = CodeOutput(code="print(counts.idxmax(), counts.max())", result_variable="counts")
    low = CodeOutput(code="print(counts.idxmin(), counts.min())", result_variable="counts")
    llm = FakeLLM(
        {
            "Plan": [Plan(steps=PLAN), Plan(steps=["Show the counts.", "Find the smaller group.", "Report it."])],
            "CodeOutput": [counts, show, top, show, low, low],
            "CriticVerdict": [PASS] * 6,
        },
        report=["## Answer\nMore male passengers: 577 (step 3).", "## Answer\nFemale is smaller: 314 (step 3)."],
    )
    monkeypatch.setattr("agent.llm.get_llm", lambda: llm)
    at = AppTest.from_file(APP, default_timeout=180).run()
    try:
        ask(at, review_plan=False)
        first = at.session_state["result"]

        at.button[1].click().run()                       # "Ask" with nothing typed
        assert at.error[0].value == "Enter a follow-up question."
        assert at.session_state["result"] is first

        at.text_input[0].input("And which group is smaller?").run()
        at.button[1].click().run()

        assert not at.exception and not at.error
        second = at.session_state["result"]
        assert second["question"] == "And which group is smaller?"
        assert second["history"][1]["stdout"] == "female 314\n"   # reused `counts` from question 1
        assert Path(second["run_dir"]) == Path(first["run_dir"]) / "q2"
        assert at.session_state["earlier"] == [first]
        page = "\n".join(m.value for m in at.markdown)
        assert "Female is smaller: 314 (step 3)." in page
        assert "More male passengers: 577 (step 3)." in page      # inside the earlier-question expander
        assert at.expander[0].label == f"Earlier question 1: {QUESTION}"
        assert "Earlier question: " + QUESTION in llm.prompts_for("Plan")[1]
        assert at.text_input[0].value == ""                        # a fresh box for the next follow-up
    finally:
        if "run" in at.session_state:
            run = at.session_state["run"]
            run.close()
            shutil.rmtree(run.session_dir, ignore_errors=True)


def test_earlier_answers_stay_visible_while_a_follow_up_plan_is_reviewed(monkeypatch):
    counts = CodeOutput(code="counts = df['Sex'].value_counts()\nprint(counts.to_string())", result_variable="counts")
    top = CodeOutput(code="print(counts.idxmax(), counts.max())", result_variable="counts")
    llm = FakeLLM(
        {
            "Plan": [Plan(steps=PLAN), Plan(steps=["Show the counts.", "Find the smaller group.", "Report it."])],
            "CodeOutput": [counts, counts, top],
            "CriticVerdict": [PASS] * 3,
        },
        report="## Answer\nMore male passengers: 577 (step 3).",
    )
    monkeypatch.setattr("agent.llm.get_llm", lambda: llm)
    at = AppTest.from_file(APP, default_timeout=180).run()
    try:
        ask(at, review_plan=True)
        at.button[1].click().run()                       # approve the first plan
        at.text_input[0].input("And which group is smaller?").run()
        at.button[1].click().run()                       # ask the follow-up

        # the follow-up is waiting for plan review, and the first answer is still shown
        assert not at.exception and at.session_state["run"].waiting_for_approval
        assert at.subheader[0].value == "Review the plan"
        assert at.expander[0].label == f"Earlier question 1: {QUESTION}"
        assert "More male passengers: 577 (step 3)." in "\n".join(m.value for m in at.markdown)
        assert at.text_area[1].value == "Show the counts.\nFind the smaller group.\nReport it."
    finally:
        if "run" in at.session_state:
            run = at.session_state["run"]
            run.close()
            shutil.rmtree(run.session_dir, ignore_errors=True)
