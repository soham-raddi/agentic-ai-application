"""Answer extraction and scoring (SPEC §8.2).

Extraction is one structured LLM call that pulls the final answer out of the
prose report in the question's `answer_type`. Scoring itself is plain Python.
"""
from __future__ import annotations

import math

from pydantic import BaseModel, Field

from agent import prompts
from agent.llm import structured_call

DEFAULT_TOLERANCE = 0.01


class NumberAnswer(BaseModel):
    """The single number that answers the question."""

    value: float | None = Field(
        description="The final numeric answer, or null if the report does not give one."
    )


class CategoryAnswer(BaseModel):
    """The single category or name that answers the question."""

    value: str | None = Field(
        description="The final answer as a short label exactly as it appears in the data, "
        "or null if the report does not give one."
    )


class ListAnswer(BaseModel):
    """The list of items that answers the question."""

    values: list[str] = Field(
        description="The final answer as a list of items, in the order the report gives them. "
        "Empty if the report does not give one."
    )


ANSWER_MODELS = {"number": NumberAnswer, "category": CategoryAnswer, "list": ListAnswer}

def extract_answer(llm, question: str, answer_type: str, report: str):
    """Final answer from `report`: float | str | list[str] | None."""
    schema = ANSWER_MODELS[answer_type]
    messages = [
        ("system", prompts.EXTRACT_SYSTEM),
        ("human", prompts.EXTRACT_USER.format(question=question, report=report)),
    ]
    result = structured_call(llm, schema, messages)
    return result.values if answer_type == "list" else result.value


# -- scoring -------------------------------------------------------------------

def score_number(answer, expected, tolerance: float = DEFAULT_TOLERANCE) -> bool:
    """Relative error <= tolerance (absolute error when the expected value is 0)."""
    try:
        answer, expected = float(answer), float(expected)
    except (TypeError, ValueError):
        return False
    if math.isnan(answer) or math.isinf(answer):
        return False
    if expected == 0:
        return abs(answer) <= tolerance
    return abs(answer - expected) / abs(expected) <= tolerance


def normalise_item(item) -> str:
    """Comparable form of a category or list element: '2014', 2014 and 2014.0 are equal."""
    text = str(item).strip().casefold()
    try:
        number = float(text.replace(",", ""))
    except ValueError:
        return " ".join(text.split())
    return f"{number:g}"


def score_category(answer, expected) -> bool:
    if answer is None:
        return False
    return normalise_item(answer) == normalise_item(expected)


def score_list(answer, expected, ordered: bool = False) -> bool:
    if not isinstance(answer, (list, tuple)):
        return False
    got = [normalise_item(a) for a in answer]
    want = [normalise_item(e) for e in expected]
    if ordered:
        return got == want
    return len(got) == len(set(got)) and set(got) == set(want)


def score(question: dict, answer) -> bool | None:
    """True/False for auto-scored questions; None for `open` ones."""
    kind = question["answer_type"]
    if kind == "open":
        return None
    if kind == "number":
        return score_number(answer, question["expected"], question.get("tolerance", DEFAULT_TOLERANCE))
    if kind == "category":
        return score_category(answer, question["expected"])
    if kind == "list":
        return score_list(answer, question["expected"], ordered=bool(question.get("ordered")))
    raise ValueError(f"unknown answer_type {kind!r} in question {question.get('id')}")
