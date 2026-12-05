"""Pydantic models for structured LLM output."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


MAX_PLAN_STEPS = 6


class Plan(BaseModel):
    """An ordered analysis plan."""

    steps: list[str] = Field(
        min_length=3,
        max_length=MAX_PLAN_STEPS,
        description="3 to 6 concrete, checkable analysis steps. The last one directly answers the question.",
    )


class RevisedPlan(BaseModel):
    """Replacement steps after a step failed."""

    steps: list[str] = Field(
        min_length=1,
        max_length=MAX_PLAN_STEPS,
        description="New steps that replace the failed step and every step after it. "
        "The last one directly answers the question.",
    )


class CodeOutput(BaseModel):
    """Python code for one analysis step."""

    code: str = Field(description="Complete Python code for this step. Plain code, no markdown fences.")
    result_variable: str = Field(description="Name of the variable that holds this step's main result.")


class CriticVerdict(BaseModel):
    """Judgement on whether a step's output achieves its goal."""

    verdict: Literal["pass", "retry", "replan"]
    reason: str = Field(description="One or two sentences explaining the verdict.")
    fix_hint: str = Field(description="For retry: the specific change to make. Empty string for pass.")
