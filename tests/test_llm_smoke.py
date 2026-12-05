"""Live smoke test. Skipped by default; run with `pytest -m llm` (uses real tokens)."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.llm
def test_answers_one_eval_question_with_the_real_model(tmp_path):
    from agent.llm import get_llm
    from agent.run import run_agent
    from eval import scoring

    with open(ROOT / "eval" / "questions.jsonl", encoding="utf-8") as f:
        question = json.loads(f.readline())
    llm = get_llm()
    final = run_agent(
        str(ROOT / "datasets" / question["dataset"]), question["question"],
        runs_dir=str(tmp_path),
    )
    assert final["final_report"]
    answer = scoring.extract_answer(
        llm, question["question"], question["answer_type"], final["final_report"]
    )
    assert scoring.score(question, answer) is True
