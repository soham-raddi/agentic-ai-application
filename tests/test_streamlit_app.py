"""Page tests: drive the Streamlit page headlessly with a scripted LLM (no network)."""
import shutil
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from agent.models import CodeOutput, CriticVerdict, Plan, RevisedPlan  # noqa: E402
from agent.nodes.sandbox_node import SANDBOXES  # noqa: E402
from tests.fakes import FakeLLM  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py")
QUESTION = "Were there more male or female passengers?"
PLAN = ["Count passengers by sex.", "Chart the counts.", "Report the larger group."]
PASS = CriticVerdict(verdict="pass", reason="ok", fix_hint="")

COUNTS = CodeOutput(code="counts = df['Sex'].value_counts()\nprint(counts.to_string())", result_variable="counts")
CRASH = CodeOutput(code="broken = len(df) // 0", result_variable="broken")
CHART = CodeOutput(
    code="counts.plot(kind='bar')\nplt.savefig(f'charts/step_{2}.png', bbox_inches='tight')\nplt.close()\nprint('chart saved')",
    result_variable="counts",
)
TOP = CodeOutput(code="print(counts.idxmax(), counts.max())", result_variable="counts")
LOW = CodeOutput(code="print(counts.idxmin(), counts.min())", result_variable="counts")
SHOW = CodeOutput(code="print(counts.to_string())", result_variable="counts")
FIRST_REPORT = "## Answer\nMore male passengers: 577 (step 3)."


def page(monkeypatch, llm, review=True):
    """The page with `llm` as the model, Titanic selected, and plan review on or off."""
    monkeypatch.setattr("agent.llm.get_llm", lambda: llm)
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.sidebar.radio[0].set_value("titanic.csv").run()
    if not review:
        at.sidebar.toggle[0].set_value(False).run()
    return at


def ask(at, question):
    return at.chat_input[0].set_value(question).run()


def button(at, label):
    return next(b for b in at.button if b.label == label)


def page_text(at):
    return "\n".join(m.value for m in at.markdown)


@pytest.fixture
def cleanup():
    """Closes the page's run and removes its folders after a test."""
    pages = []
    yield pages.append
    for at in pages:
        run = at.session_state["run"] if "run" in at.session_state else None
        if run is not None:
            run.close()
        for result in (at.session_state["log"] if "log" in at.session_state else []):
            shutil.rmtree(Path(result["run_dir"]).parents[0] if Path(result["run_dir"]).name.startswith("q")
                          else result["run_dir"], ignore_errors=True)


def test_first_visit_shows_the_guide_and_examples():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert "How it works" in page_text(at)
    assert at.sidebar.toggle[0].value is True                           # plan review on by default
    assert at.chat_input[0].placeholder == "Ask a question about your data, then press Enter"
    assert [b.label for b in at.button if b.key and b.key.startswith("example_")]  # example questions
    assert "Preview: 1,461 rows, 6 columns" in [e.label for e in at.sidebar.expander]

    # uploading comes first; the samples are the fallback
    assert at.sidebar.header[0].value == "1. Your data"
    assert "**No file to hand? Try a sample:**" in [m.value for m in at.sidebar.markdown]
    assert at.sidebar.radio[0].options == ["Seattle weather", "Superstore sales", "Titanic passengers"]


def test_question_runs_straight_through_and_shows_answer_and_work(monkeypatch, cleanup):
    llm = FakeLLM({"Plan": [Plan(steps=PLAN)], "CodeOutput": [COUNTS, CRASH, CHART, TOP], "CriticVerdict": [PASS] * 3},
                  report=FIRST_REPORT)
    at = page(monkeypatch, llm, review=False)
    cleanup(at)
    ask(at, QUESTION)

    assert not at.exception and not at.error
    assert [e.label for e in at.expander if e.label.startswith("**")] == [f"**{QUESTION}**"]
    assert [t.label for t in at.tabs] == ["Answer", "How it was worked out"]
    text = page_text(at)
    assert "More male passengers: 577 (step 3)." in text
    assert "##### Answer" in text                                        # report headings made smaller
    assert "**Step 2: Chart the counts.**  \n:gray[passed, 2 attempts]" in text
    assert "broken = len(df) // 0" in [c.value for c in at.code]         # the failed attempt is shown too
    assert "male 577" in [c.value for c in at.code]
    assert any("Critic: retry. [det]" in c.value for c in at.caption)
    result = at.session_state["log"][0]
    assert (Path(result["run_dir"]) / "charts" / "step_2.png").is_file()
    assert result["run_id"] in SANDBOXES                                  # session stays open for follow-ups
    assert at.chat_input[0].placeholder == "Ask a follow-up, or another question about this data"
    assert "How it works" not in text


def test_plan_review_then_edited_plan_runs(monkeypatch, cleanup):
    llm = FakeLLM({"Plan": [Plan(steps=PLAN)], "CodeOutput": [COUNTS, TOP], "CriticVerdict": [PASS] * 2},
                  report=FIRST_REPORT)
    at = page(monkeypatch, llm)
    cleanup(at)
    ask(at, QUESTION)

    # paused: the plan is shown in a form, nothing has run, and the chat box waits
    assert not at.exception and not at.error
    assert at.subheader[0].value == "Review the plan"
    assert at.text_area[0].value == "\n".join(PLAN)
    assert at.chat_input[0].disabled
    assert llm.prompts_for("CodeOutput") == []

    at.text_area[0].input("   ")  # submitted together with the button, as a form does
    button(at, "Approve and run").click().run()
    assert "between 1 and 6 steps" in at.error[0].value                  # an empty plan is refused
    assert at.session_state["run"].waiting_for_approval

    edited = ["Count passengers by sex.", "Report which sex had more passengers."]
    at.text_area[0].input("\n".join(edited))
    button(at, "Approve and run").click().run()

    assert not at.exception and not at.error
    result = at.session_state["log"][0]
    assert result["plan"] == edited
    assert "More male passengers: 577 (step 3)." in page_text(at)
    assert not at.chat_input[0].disabled


def test_cancelling_the_first_question_ends_the_session(monkeypatch, cleanup):
    llm = FakeLLM({"Plan": [Plan(steps=PLAN)]})
    at = page(monkeypatch, llm)
    cleanup(at)
    ask(at, QUESTION)
    run = at.session_state["run"]
    kernel = run.sandbox._km
    button(at, "Cancel this question").click().run()

    assert "run" not in at.session_state and at.session_state["log"] == []
    assert not kernel.is_alive() and run.run_id not in SANDBOXES
    assert "How it works" in page_text(at)
    shutil.rmtree(run.session_dir, ignore_errors=True)


def test_follow_ups_build_an_faq_of_questions_and_answers(monkeypatch, cleanup):
    llm = FakeLLM(
        {
            "Plan": [Plan(steps=PLAN), Plan(steps=["Show the counts.", "Find the smaller group.", "Report it."])],
            "CodeOutput": [COUNTS, SHOW, TOP, SHOW, LOW, LOW],
            "CriticVerdict": [PASS] * 6,
        },
        report=[FIRST_REPORT, "## Answer\nFemale is smaller: 314 (step 3)."],
    )
    at = page(monkeypatch, llm, review=False)
    cleanup(at)
    ask(at, QUESTION)
    ask(at, "And which group is smaller?")

    assert not at.exception and not at.error
    entries = [e for e in at.expander if e.label.startswith("**")]
    assert [e.label for e in entries] == [f"**{QUESTION}**", "**And which group is smaller?**"]
    assert [e.proto.expanded for e in entries] == [False, True]          # newest answer open
    text = page_text(at)
    assert "More male passengers: 577 (step 3)." in text and "Female is smaller: 314 (step 3)." in text
    second = at.session_state["log"][1]
    assert second["history"][1]["stdout"] == "female 314\n"              # reused `counts` from the first question
    assert "Earlier question: " + QUESTION in llm.prompts_for("Plan")[1]
    assert "2 questions answered" in "\n".join(c.value for c in at.sidebar.caption)


def test_earlier_answers_stay_visible_while_a_follow_up_is_reviewed_and_can_be_cancelled(monkeypatch, cleanup):
    llm = FakeLLM(
        {
            "Plan": [Plan(steps=PLAN), Plan(steps=["Show the counts.", "Find the smaller group.", "Report it."])],
            "CodeOutput": [COUNTS, COUNTS, TOP],
            "CriticVerdict": [PASS] * 3,
        },
        report=FIRST_REPORT,
    )
    at = page(monkeypatch, llm, review=False)
    cleanup(at)
    ask(at, QUESTION)
    at.sidebar.toggle[0].set_value(True).run()                           # switch review on mid-session
    ask(at, "And which group is smaller?")

    assert at.session_state["run"].waiting_for_approval
    assert at.expander[0].label == f"**{QUESTION}**"                 # still on the page
    assert "**And which group is smaller?**" in page_text(at)
    assert at.text_area[0].value == "Show the counts.\nFind the smaller group.\nReport it."

    button(at, "Cancel this question").click().run()
    assert not at.session_state["run"].waiting_for_approval              # follow-up dropped...
    assert len(at.session_state["log"]) == 1 and "run" in at.session_state  # ...session kept
    assert not at.chat_input[0].disabled


def test_a_revised_plan_is_shown_for_review_with_the_reason(monkeypatch, cleanup):
    llm = FakeLLM(
        {
            "Plan": [Plan(steps=PLAN)],
            "RevisedPlan": [RevisedPlan(steps=["Print the counts again.", "Report the larger group."])],
            "CodeOutput": [COUNTS, CRASH, CRASH, CRASH, SHOW, TOP],
            "CriticVerdict": [PASS] * 3,
        },
        report=FIRST_REPORT,
    )
    at = page(monkeypatch, llm)
    cleanup(at)
    ask(at, QUESTION)
    button(at, "Approve and run").click().run()

    assert not at.exception and at.session_state["run"].waiting_for_approval
    assert at.subheader[0].value == "Review the revised plan"
    assert "Step 2 failed (Chart the counts.)" in at.warning[0].value and "ZeroDivisionError" in at.warning[0].value
    assert "Already done:\n1. Count passengers by sex." in page_text(at)
    assert at.text_area[0].value == "Print the counts again.\nReport the larger group."

    button(at, "Approve and run").click().run()
    result = at.session_state["log"][0]
    assert result["plan"] == [PLAN[0], "Print the counts again.", "Report the larger group."]
    assert result["failed_steps"] == [] and result["replan_count"] == 1
    assert any("Earlier plan, replaced after it failed: Chart the counts." in c.value for c in at.caption)


def test_example_button_asks_that_question(monkeypatch, cleanup):
    llm = FakeLLM({"Plan": [Plan(steps=PLAN)]})
    at = page(monkeypatch, llm)
    cleanup(at)
    example = at.button(key="example_0")
    label = example.label
    example.click().run()
    assert at.session_state["run"].waiting_for_approval
    assert at.session_state["run"].state()["question"] == label


def test_switching_data_starts_a_new_session(monkeypatch, cleanup):
    llm = FakeLLM({"Plan": [Plan(steps=PLAN)], "CodeOutput": [COUNTS, SHOW, TOP], "CriticVerdict": [PASS] * 3},
                  report=FIRST_REPORT)
    at = page(monkeypatch, llm, review=False)
    cleanup(at)
    ask(at, QUESTION)
    run = at.session_state["run"]
    log = list(at.session_state["log"])
    at.sidebar.radio[0].set_value("superstore.csv").run()

    assert at.session_state["log"] == [] and "run" not in at.session_state
    assert not run.sandbox._km.is_alive() if run.sandbox._km else True
    assert "How it works" in page_text(at)
    shutil.rmtree(Path(log[0]["run_dir"]), ignore_errors=True)


def test_rate_limit_message_is_readable():
    import importlib.util

    spec = importlib.util.spec_from_file_location("page_module", APP)
    source = Path(APP).read_text(encoding="utf-8").replace("\nmain()\n", "\n")
    module = importlib.util.module_from_spec(spec)
    exec(compile(source, APP, "exec"), module.__dict__)

    class RateLimitError(Exception):
        pass

    assert "per-minute" in module.friendly_error(RateLimitError("tokens per minute (TPM)"))
    assert "daily" in module.friendly_error(RateLimitError("tokens per day (TPD)"))
    assert module.friendly_error(ValueError("bad")) == "Something went wrong: ValueError: bad"
