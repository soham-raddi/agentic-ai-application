import json
import shutil

import pandas as pd
import pytest

from eval import reference_answers as ra

ANSWER_TYPES = {"number", "category", "list", "open"}
DIFFICULTIES = {"lookup", "aggregation", "comparison", "multi_step"}


def test_questions_file_is_well_formed():
    questions = ra.load_questions()
    ids = [q["id"] for q in questions]
    assert len(ids) == len(set(ids)), "duplicate question ids"
    for q in questions:
        assert {"id", "dataset", "question", "answer_type", "difficulty"} <= q.keys()
        assert q["answer_type"] in ANSWER_TYPES
        assert q["difficulty"] in DIFFICULTIES
        if q["answer_type"] == "number":
            assert "tolerance" in q
        if q["answer_type"] != "open":
            assert q["id"] in ra.REFERENCE, f"no reference function for {q['id']}"


def test_regenerate_writes_expected_values(tmp_path):
    """Self-contained: a tiny dataset and question file, no real datasets needed."""
    pd.DataFrame({
        "Sex": ["female", "female", "male", "female"],
        "Survived": [1, 0, 0, 1],
    }).to_csv(tmp_path / "titanic.csv", index=False)
    qpath = tmp_path / "questions.jsonl"
    rows = [
        {"id": "titanic_01", "dataset": "titanic.csv", "question": "q",
         "answer_type": "number", "difficulty": "aggregation",
         "expected": None, "tolerance": 0.01},
        {"id": "why_01", "dataset": "titanic.csv", "question": "why?",
         "answer_type": "open", "difficulty": "multi_step", "expected": None},
    ]
    qpath.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    ra.regenerate(qpath, tmp_path)

    out = ra.load_questions(qpath)
    assert out[0]["expected"] == 0.6667
    assert out[1]["expected"] is None  # open questions are left alone


def test_regenerate_fails_on_missing_reference(tmp_path):
    pd.DataFrame({"a": [1]}).to_csv(tmp_path / "x.csv", index=False)
    qpath = tmp_path / "questions.jsonl"
    qpath.write_text(json.dumps({
        "id": "nope_01", "dataset": "x.csv", "question": "q",
        "answer_type": "number", "difficulty": "lookup",
        "expected": None, "tolerance": 0.01,
    }) + "\n", encoding="utf-8")
    with pytest.raises(KeyError):
        ra.regenerate(qpath, tmp_path)


def test_committed_expected_values_are_current(tmp_path):
    """The checked-in JSONL must match what the reference code computes."""
    questions = ra.load_questions()
    missing = {q["dataset"] for q in questions if not (ra.DATASETS_DIR / q["dataset"]).exists()}
    if missing:
        pytest.skip(f"datasets not present: {sorted(missing)}")
    copy = tmp_path / "questions.jsonl"
    shutil.copy(ra.QUESTIONS_PATH, copy)
    assert ra.regenerate(copy, ra.DATASETS_DIR) == questions
