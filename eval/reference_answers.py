"""Ground truth for eval/questions.jsonl, as reviewable pandas code (SPEC §8.1).

One small function per question id. Running this module recomputes every
`expected` value and writes it back into the JSONL:

    python -m eval.reference_answers

Adding a question: add a line to questions.jsonl (leave "expected": null),
add a function here decorated with @reference("<id>"), then run the script.
Questions with answer_type "open" are scored manually and need no function.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS_PATH = ROOT / "eval" / "questions.jsonl"
DATASETS_DIR = ROOT / "datasets"

REFERENCE: dict[str, Callable[[pd.DataFrame], object]] = {}


def reference(question_id: str):
    def register(fn):
        if question_id in REFERENCE:
            raise ValueError(f"duplicate reference function for {question_id}")
        REFERENCE[question_id] = fn
        return fn
    return register


# --------------------------------------------------------------------------
# Titanic
# --------------------------------------------------------------------------

@reference("titanic_01")
def titanic_01(df: pd.DataFrame) -> float:
    """Survival rate of female passengers, as a fraction."""
    return round(float(df.loc[df["Sex"] == "female", "Survived"].mean()), 4)


@reference("titanic_02")
def titanic_02(df: pd.DataFrame) -> str:
    """Embarkation port code with the highest mean fare."""
    return str(df.groupby("Embarked")["Fare"].mean().idxmax())


# --------------------------------------------------------------------------
# Seattle weather
# --------------------------------------------------------------------------

@reference("weather_01")
def weather_01(df: pd.DataFrame) -> list[int]:
    """Years ranked by total precipitation, wettest first."""
    year = pd.to_datetime(df["date"]).dt.year
    totals = df.groupby(year)["precipitation"].sum().sort_values(ascending=False)
    return [int(y) for y in totals.index]


# --------------------------------------------------------------------------

def load_questions(path: Path = QUESTIONS_PATH) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def regenerate(
    questions_path: Path = QUESTIONS_PATH, datasets_dir: Path = DATASETS_DIR
) -> list[dict]:
    """Recompute `expected` for every non-open question and rewrite the JSONL."""
    questions = load_questions(questions_path)
    frames: dict[str, pd.DataFrame] = {}
    for q in questions:
        if q["answer_type"] == "open":
            continue
        if q["id"] not in REFERENCE:
            raise KeyError(f"no reference function registered for {q['id']}")
        if q["dataset"] not in frames:
            frames[q["dataset"]] = pd.read_csv(Path(datasets_dir) / q["dataset"])
        # copy so one reference function cannot affect another
        q["expected"] = REFERENCE[q["id"]](frames[q["dataset"]].copy())
    with open(questions_path, "w", encoding="utf-8", newline="\n") as f:
        for q in questions:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    return questions


if __name__ == "__main__":
    for q in regenerate():
        print(f"{q['id']:<14} {q['answer_type']:<9} expected={q.get('expected')!r}")
