"""v2: follow-up questions in the same kernel. Scripted LLM, real kernel."""
from pathlib import Path

import pytest

from agent import prompts
from agent.models import CodeOutput, Plan
from agent.nodes.sandbox_node import SANDBOXES
from agent.run import AgentRun
from tests.fakes import FakeLLM, use_llm

FIXTURE = str(Path(__file__).parent / "fixtures" / "small.csv")

FIRST_PLAN = Plan(steps=["Add a month column.", "Compute total revenue per region with a chart.", "Report the top region."])
SECOND_PLAN = Plan(steps=["Find the lowest region.", "Chart revenue by month.", "Report the lowest region."])


def code(source: str, variable: str = "result") -> CodeOutput:
    return CodeOutput(code=source, result_variable=variable)


CHART = "plt.savefig(f'charts/step_2.png', bbox_inches='tight')\nplt.close()\n"
FIRST_CODES = [
    code("df['month'] = pd.to_datetime(df['order_date']).dt.month\nprint(df['month'].tolist())", "df"),
    code("totals = df.groupby('region')['revenue'].sum()\ntotals.plot(kind='bar')\n" + CHART + "print(totals.to_string())", "totals"),
    code("top_region = totals.idxmax()\nprint(top_region, totals.max())", "top_region"),
]
SECOND_CODES = [
    # uses `totals` from the first question without recomputing it
    code("lowest_region = totals.idxmin()\nprint(lowest_region, totals.min())", "lowest_region"),
    # uses the `month` column the first question added to df
    code("by_month = df.groupby('month')['revenue'].sum()\nby_month.plot(kind='bar')\n" + CHART + "print(by_month.to_string())", "by_month"),
    code("print(lowest_region, totals.min(), 'vs', top_region)", "lowest_region"),
]
FIRST_REPORT = "## Answer\nSouth has the highest revenue, 500.0 (step 3)."
SECOND_REPORT = "## Answer\nEast is lowest with 0.0 (step 1), far below the 500.0 of South."


@pytest.fixture
def session(tmp_path):
    llm = FakeLLM(
        {"Plan": [FIRST_PLAN, SECOND_PLAN], "CodeOutput": FIRST_CODES + SECOND_CODES},
        report=[FIRST_REPORT, SECOND_REPORT],
    )
    with use_llm(llm):
        run = AgentRun(FIXTURE, "Which region has the highest revenue?", config={"llm_critic": False}, runs_dir=str(tmp_path))
        first = run.start()
        yield run, first, llm
        run.close()


def test_follow_up_reuses_the_kernel_and_its_variables(session):
    run, first, _ = session
    kernel = run.sandbox._km
    second = run.ask("And which region is lowest?")

    assert run.sandbox._km is kernel and kernel.is_alive()   # same kernel, not a new one
    assert second["question"] == "And which region is lowest?"
    assert second["failed_steps"] == []
    # each question has its own history, numbered from step 1
    assert [(r["step_id"], r["attempt"], r["critic_verdict"]) for r in second["history"]] == [
        (1, 1, "pass"), (2, 1, "pass"), (3, 1, "pass"),
    ]
    assert second["history"][0]["stdout"] == "East 0.0\n"                 # used `totals` from question 1
    assert second["history"][2]["stdout"] == "East 0.0 vs South\n"       # and `top_region`
    assert len(first["history"]) == 3 and first["question"] != second["question"]


def test_follow_up_prompts_carry_the_earlier_question(session):
    run, _, llm = session
    run.ask("And which region is lowest?")
    first_planner, second_planner = llm.prompts_for("Plan")
    assert "follow-up" not in first_planner
    assert "This is a follow-up question." in second_planner
    assert "Earlier question: Which region has the highest revenue?" in second_planner
    assert "South has the highest revenue, 500.0 (step 3)." in second_planner
    assert "Variables it created: totals, top_region" in second_planner

    coder_prompts = llm.prompts_for("CodeOutput")
    assert "Earlier question" not in coder_prompts[0]
    assert "Variables it created: totals, top_region" in coder_prompts[3]
    # the follow-up's own "previous steps" start empty: step 1 of a new question
    assert prompts.NO_PREVIOUS_STEPS in coder_prompts[3]


def test_columns_added_by_an_earlier_question_are_not_flagged(session):
    run, _, _ = session
    assert run.turns[0]["new_columns"] == ["month"]
    second = run.ask("And which region is lowest?")
    month_step = second["history"][1]
    assert "df.groupby('month')" in month_step["code"]
    assert month_step["critic_verdict"] == "pass" and month_step["attempt"] == 1


def test_each_question_gets_its_own_folder_report_and_charts(session):
    run, first, _ = session
    first_dir = Path(first["run_dir"])
    first_chart = first_dir / "charts" / "step_2.png"
    before = first_chart.read_bytes()

    second = run.ask("And which region is lowest?")
    second_dir = Path(second["run_dir"])
    assert second_dir == first_dir / "q2"
    assert (first_dir / "report.md").read_text(encoding="utf-8").startswith(FIRST_REPORT)
    assert (second_dir / "report.md").read_text(encoding="utf-8").startswith(SECOND_REPORT)
    # both questions saved charts/step_2.png; the first one is untouched
    assert first_chart.read_bytes() == before
    assert second["history"][1]["charts"] == [str(second_dir / "charts" / "step_2.png")]
    assert (second_dir / "charts" / "step_2.png").read_bytes() != before


def test_a_number_repeated_from_an_earlier_answer_is_grounded(session):
    run, _, _ = session
    second = run.ask("And which region is lowest?")
    # 500.0 is not printed by any step of the follow-up; it comes from the first answer
    assert not any("500.0" in r["stdout"] for r in second["history"])
    assert second["ungrounded_numbers"] == []
    assert "Warning" not in second["final_report"]


def test_ask_is_refused_before_the_first_question_finishes(tmp_path):
    llm = FakeLLM({"Plan": [FIRST_PLAN], "CodeOutput": list(FIRST_CODES)}, report=FIRST_REPORT)
    with use_llm(llm):
        run = AgentRun(FIXTURE, "q", config={"llm_critic": False}, runs_dir=str(tmp_path), approve_plan=True)
        try:
            with pytest.raises(RuntimeError, match="Finish the current question"):
                run.ask("too early")          # not started
            run.start()
            assert run.waiting_for_approval
            with pytest.raises(RuntimeError, match="Finish the current question"):
                run.ask("still waiting")      # paused for plan approval
            run.resume()
            with pytest.raises(RuntimeError, match="already started"):
                run.start()
            assert len(run.turns) == 1
        finally:
            run.close()
    assert run.run_id not in SANDBOXES


def test_follow_up_with_plan_review_pauses_again(tmp_path):
    llm = FakeLLM(
        {"Plan": [FIRST_PLAN, SECOND_PLAN], "CodeOutput": FIRST_CODES + SECOND_CODES},
        report=[FIRST_REPORT, SECOND_REPORT],
    )
    with use_llm(llm):
        run = AgentRun(FIXTURE, "q1", config={"llm_critic": False}, runs_dir=str(tmp_path), approve_plan=True)
        try:
            run.start()
            run.resume()
            state = run.ask("q2")
            assert run.waiting_for_approval and state["plan"] == SECOND_PLAN.steps
            assert state["history"] == [] and len(run.turns) == 1
            final = run.resume()
            assert len(run.turns) == 2 and final["final_report"].startswith(SECOND_REPORT)
        finally:
            run.close()


def test_only_the_last_few_questions_are_shown_and_answers_are_cut():
    turns = [
        {"question": f"question {i}", "answer": "x" * 2000, "variables": [f"v{i}"], "new_columns": []}
        for i in range(1, 6)
    ]
    text = prompts.format_previous_turns(turns)
    assert "question 1" not in text and "question 2" not in text
    assert all(f"Earlier question: question {i}" in text for i in (3, 4, 5))
    assert "x" * (prompts.PREVIOUS_ANSWER_MAX_CHARS + 1) not in text
    assert prompts.format_previous_turns([]) == ""
