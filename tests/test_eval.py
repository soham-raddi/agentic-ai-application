"""Evaluation harness tests: scoring, metrics, summary, and one run with a scripted LLM."""
import csv
import json
from pathlib import Path

import pytest

from agent.models import CodeOutput, Plan
from eval import run_eval, scoring
from tests.fakes import FakeLLM, use_llm

FIXTURES = Path(__file__).parent / "fixtures"


def run_config(name, questions, llm, *args, **kwargs):
    """run_eval.run_config with `llm` used both by the agent and for extraction."""
    with use_llm(llm):
        return run_eval.run_config(name, questions, llm, *args, **kwargs)


# -- scoring -----------------------------------------------------------------------

@pytest.mark.parametrize("answer, expected, tolerance, ok", [
    (0.742, 0.742, 0.01, True),
    (0.7494, 0.742, 0.01, True),     # 0.997 % off
    (0.75, 0.742, 0.01, False),      # 1.08 % off
    (74.2, 0.742, 0.01, False),      # percentage given for a fraction
    ("0.742", 0.742, 0.01, True),
    (-5.0, -5.02, 0.01, True),
    (0.004, 0, 0.01, True),          # expected 0 uses absolute error
    (0.02, 0, 0.01, False),
    (None, 0.742, 0.01, False),
    ("n/a", 0.742, 0.01, False),
    (float("nan"), 0.742, 0.01, False),
])
def test_score_number(answer, expected, tolerance, ok):
    assert scoring.score_number(answer, expected, tolerance) is ok


def test_score_category():
    assert scoring.score_category("c", "C")
    assert scoring.score_category("  Office   Supplies ", "office supplies")
    assert scoring.score_category("3", 3) and scoring.score_category("3.0", 3)
    assert not scoring.score_category("S", "C")
    assert not scoring.score_category(None, "C")


def test_score_list():
    expected = [2014, 2012, 2015, 2013]
    assert scoring.score_list(["2014", "2012", "2015", "2013"], expected, ordered=True)
    assert not scoring.score_list(["2012", "2014", "2015", "2013"], expected, ordered=True)
    assert scoring.score_list(["2012", "2014", "2015", "2013"], expected, ordered=False)
    assert not scoring.score_list(["2014", "2012", "2015"], expected)
    assert not scoring.score_list(["2014", "2014", "2012", "2015", "2013"], expected)  # duplicates
    assert scoring.score_list(["West", "east"], ["East", "West"])
    assert not scoring.score_list(None, expected) and not scoring.score_list("2014", expected)


def test_score_dispatches_on_answer_type():
    assert scoring.score({"answer_type": "open"}, "anything") is None
    assert scoring.score({"answer_type": "number", "expected": 10, "tolerance": 0.1}, 10.9) is True
    assert scoring.score({"answer_type": "number", "expected": 10}, 10.9) is False  # default 1 %
    assert scoring.score({"answer_type": "category", "expected": "C"}, "c") is True
    ranked = {"answer_type": "list", "expected": [1, 2], "ordered": True}
    assert scoring.score(ranked, ["2", "1"]) is False
    assert scoring.score(dict(ranked, ordered=False), ["2", "1"]) is True
    with pytest.raises(ValueError):
        scoring.score({"answer_type": "essay", "id": "x"}, "")


def test_extract_answer_uses_the_schema_for_the_answer_type():
    llm = FakeLLM({
        "NumberAnswer": [scoring.NumberAnswer(value=0.74)],
        "CategoryAnswer": [scoring.CategoryAnswer(value="C")],
        "ListAnswer": [scoring.ListAnswer(values=["a", "b"])],
    })
    assert scoring.extract_answer(llm, "q?", "number", "report") == 0.74
    assert scoring.extract_answer(llm, "q?", "category", "report") == "C"
    assert scoring.extract_answer(llm, "q?", "list", "report") == ["a", "b"]
    assert "Question: q?" in llm.prompts_for("NumberAnswer")[0]


# -- per-question analysis -------------------------------------------------------

def rec(step, attempt, verdict, feedback, error=None):
    return {"step_id": step, "attempt": attempt, "critic_verdict": verdict,
            "critic_feedback": feedback, "error": error}


HISTORY = [
    rec(1, 1, "retry", "[det] The code raised an error", error="ZeroDivisionError: x"),
    rec(1, 2, "pass", "[llm] fine"),
    rec(2, 1, "retry", "[llm] wrong aggregation Fix: use sum"),
    rec(2, 2, "retry", "[det] The code uses column(s) that do not exist in df: 'x'."),
    rec(2, 3, "retry", "[det] The code timed out.", error="TimeoutError: execution exceeded 30 s"),
    rec(3, 1, "pass", "[det] passed deterministic checks"),
]


def test_step_stats():
    assert run_eval.step_stats(HISTORY) == {
        "steps": 3, "attempts": 6, "first_try_passes": 1, "det_catches": 3, "llm_catches": 1,
    }
    assert run_eval.step_stats([])["steps"] == 0


def test_failure_categories():
    assert run_eval.failure_categories(HISTORY, [2], ["61.2"], False) == [
        "wrong_column", "wrong_logic", "crashed_code", "ungrounded_report", "timeout",
    ]
    clean = [rec(1, 1, "pass", "[llm] ok")]
    assert run_eval.failure_categories(clean, [], [], True) == []
    # wrong answer although every step passed: a logic error nobody caught
    assert run_eval.failure_categories(clean, [], [], False) == ["wrong_logic"]
    # wrong answer because a step failed is not counted as silent wrong logic
    assert run_eval.failure_categories(clean, [1], [], False) == []
    key_error = [rec(1, 1, "pass", "[det] critic disabled", error="KeyError: 'Revenue'")]
    assert run_eval.failure_categories(key_error, [], [], None) == ["wrong_column", "crashed_code"]


def row(qid, difficulty, correct, **overrides):
    base = {
        "id": qid, "difficulty": difficulty, "correct": correct, "answer_type": "number",
        "steps": 4, "attempts": 5, "first_try_passes": 3, "det_catches": 1, "llm_catches": 0,
        "tokens": 1000, "latency_s": 10.0, "failed_steps": [], "failure_categories": [],
    }
    base.update(overrides)
    return base


def test_aggregate():
    rows = [
        row("a", "lookup", True),
        row("b", "lookup", False, failure_categories=["wrong_logic"]),
        row("c", "aggregation", True, attempts=4, first_try_passes=4, det_catches=0, tokens=3000, latency_s=20.0),
        row("d", "multi_step", None, answer_type="open", failed_steps=[2], llm_catches=2,
            failure_categories=["wrong_logic", "timeout"]),
    ]
    m = run_eval.aggregate(rows)
    assert (m["questions"], m["scored_questions"], m["open_questions"], m["correct"]) == (4, 3, 1, 2)
    assert m["accuracy"] == 0.6667           # the open question is excluded
    assert m["accuracy_lookup"] == 0.5 and m["n_lookup"] == 2
    assert m["accuracy_aggregation"] == 1.0
    assert m["accuracy_comparison"] is None and m["n_comparison"] == 0
    assert m["accuracy_multi_step"] is None  # only an open question there
    assert m["first_try_success_rate"] == 0.8125   # 13 of 16 steps
    assert m["avg_attempts_per_step"] == 1.1875    # 19 attempts over 16 steps
    assert m["avg_steps_per_question"] == 4.0
    assert m["avg_tokens_per_question"] == 1500.0
    assert m["avg_latency_s_per_question"] == 12.5
    assert (m["critic_catches_det"], m["critic_catches_llm"]) == (3, 2)
    assert m["questions_with_failed_steps"] == 1
    assert (m["failure_wrong_logic"], m["failure_timeout"], m["failure_crashed_code"]) == (2, 1, 0)


def test_aggregate_handles_no_questions():
    m = run_eval.aggregate([])
    assert m["accuracy"] is None and m["avg_attempts_per_step"] is None


# -- output ------------------------------------------------------------------------

def test_summary_combines_configs_and_flags_small_samples(tmp_path):
    rows = [row("a", "lookup", True), row("b", "aggregation", False, failure_categories=["wrong_logic"])]
    run_eval.write_results("full", {}, "fake-model", rows, tmp_path)
    run_eval.write_results("no_critic", {"critic": False}, "fake-model", rows[:1], tmp_path)
    text = run_eval.write_summary(tmp_path).read_text(encoding="utf-8")
    assert "| Metric | full | no_critic |" in text
    assert "| Overall | 50.0% | 100.0% |" in text
    assert "| Lookup (n=1/1) | 100.0% | 100.0% |" in text
    assert "| Comparison (n=0/0) | n/a | n/a |" in text
    assert "| Wrong logic | 1 | 0 |" in text
    assert "Only 1 auto-scored questions." in text
    assert "different numbers of questions" in text
    assert "det_critic_only" not in text  # not run, so not shown


def test_summary_with_no_results(tmp_path):
    assert "No results yet" in run_eval.write_summary(tmp_path).read_text(encoding="utf-8")


# -- one config end-to-end, scripted LLM, real kernel ---------------------------------

def test_run_config_end_to_end(tmp_path):
    datasets = tmp_path / "datasets"
    datasets.mkdir()
    (datasets / "small.csv").write_bytes((FIXTURES / "small.csv").read_bytes())
    questions = [
        {"id": "small_01", "dataset": "small.csv", "question": "What is the total revenue?",
         "answer_type": "number", "difficulty": "aggregation", "expected": 800.0, "tolerance": 0.01},
        {"id": "small_02", "dataset": "small.csv", "question": "Why is West lowest?",
         "answer_type": "open", "difficulty": "multi_step", "expected": None},
        {"id": "small_03", "dataset": "missing.csv", "question": "Anything?",
         "answer_type": "category", "difficulty": "lookup", "expected": "x"},
    ]
    plan = Plan(steps=["Compute total revenue.", "Print it again.", "Report the total revenue."])
    good = CodeOutput(code="total = df['revenue'].sum()\nprint(total)", result_variable="total")
    crash = CodeOutput(code="total = len(df) // 0", result_variable="total")
    llm = FakeLLM(
        {
            "Plan": [plan, plan],
            "CodeOutput": [crash, good, good, good, good, good, good],
            "NumberAnswer": [scoring.NumberAnswer(value=800.0)],
        },
        report="## Answer\nTotal revenue is 800.0 (step 3).",
    )
    logs = []
    results = tmp_path / "results"
    result = run_config(
        "det_critic_only", questions, llm, "fake-model", results_dir=results,
        datasets_dir=datasets, use_mlflow=False, log=logs.append,
    )

    saved = json.loads((results / "det_critic_only.json").read_text(encoding="utf-8"))
    assert saved["metrics"] == result["metrics"] and saved["flags"] == {"llm_critic": False}
    first, second, third = saved["questions"]

    assert first["correct"] is True and first["answer"] == 800.0
    assert (first["steps"], first["attempts"], first["first_try_passes"], first["det_catches"]) == (3, 4, 2, 1)
    assert first["failure_categories"] == ["crashed_code"]   # recovered, but still recorded
    assert Path(first["run_dir"]).parent == results / "runs" / "det_critic_only"

    assert second["correct"] is None and "Total revenue is 800.0" in second["answer"]
    assert third["correct"] is False and third["failure_categories"] == ["agent_error"]
    assert third["error"].startswith("FileNotFoundError")

    m = result["metrics"]
    assert (m["questions"], m["scored_questions"], m["correct"], m["accuracy"]) == (3, 2, 1, 0.5)
    assert m["first_try_success_rate"] == round(5 / 6, 4)
    assert (m["critic_catches_det"], m["critic_catches_llm"]) == (1, 0)

    with open(results / "det_critic_only_open.csv", newline="", encoding="utf-8") as f:
        open_rows = list(csv.reader(f))
    assert open_rows[0] == ["id", "question", "report_answer", "manual_score", "notes"]
    assert open_rows[1][0] == "small_02" and len(open_rows) == 2

    assert len(logs) == 3 and "small_01: correct, 4 attempts" in logs[0] and "WRONG" in logs[2]
    assert not (results / "det_critic_only.partial.jsonl").exists()
    assert llm.structured["NumberAnswer"] == []  # extraction ran once, only for the scored question


class RateLimitError(Exception):
    """Stands in for the provider's error; matched by class name."""


def test_rate_limit_aborts_instead_of_scoring_wrong_and_resume_continues(tmp_path):
    datasets = tmp_path / "datasets"
    datasets.mkdir()
    (datasets / "small.csv").write_bytes((FIXTURES / "small.csv").read_bytes())
    questions = [
        {"id": f"small_0{i}", "dataset": "small.csv", "question": "What is the total revenue?",
         "answer_type": "number", "difficulty": "aggregation", "expected": 800.0, "tolerance": 0.01}
        for i in (1, 2)
    ]
    plan = Plan(steps=["Compute total revenue.", "Print it again.", "Report the total revenue."])
    good = CodeOutput(code="total = df['revenue'].sum()\nprint(total)", result_variable="total")
    report = "## Answer\nTotal revenue is 800.0 (step 3)."
    results = tmp_path / "results"
    kwargs = dict(results_dir=results, datasets_dir=datasets, use_mlflow=False)

    # the second question hits the provider's limit while planning
    llm = FakeLLM(
        {"Plan": [plan, RateLimitError("tokens per day")], "CodeOutput": [good] * 3,
         "NumberAnswer": [scoring.NumberAnswer(value=800.0)]},
        report=report,
    )
    logs = []
    with pytest.raises(run_eval.EvalAborted, match="tokens per day"):
        run_config("no_critic", questions, llm, "fake-model", log=logs.append, **kwargs)
    assert not (results / "no_critic.json").exists()        # no half-finished result is published
    partial = results / "no_critic.partial.jsonl"
    assert len(partial.read_text(encoding="utf-8").splitlines()) == 1
    assert "stopped at 2/2 (small_02); 1 question(s) saved" in logs[-1]

    # resuming runs only the missing question
    llm = FakeLLM(
        {"Plan": [plan], "CodeOutput": [good] * 3, "NumberAnswer": [scoring.NumberAnswer(value=800.0)]},
        report=report,
    )
    result = run_config("no_critic", questions, llm, "fake-model", resume=True, log=logs.append, **kwargs)
    assert result["metrics"]["correct"] == 2 and result["metrics"]["questions"] == 2
    assert llm.structured["Plan"] == []                      # exactly one agent run
    assert not partial.exists() and (results / "no_critic.json").exists()

    # without resume a stale partial file is ignored and removed
    partial.write_text('{"id": "small_01"}\n', encoding="utf-8")
    llm = FakeLLM({"Plan": [RateLimitError("again")]})
    with pytest.raises(run_eval.EvalAborted):
        run_config("no_critic", questions, llm, "fake-model", log=logs.append, **kwargs)
    assert not partial.exists()
