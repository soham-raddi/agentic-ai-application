"""Shared graph state (SPEC §4)."""
from __future__ import annotations

import operator
from typing import Annotated, TypedDict


class StepRecord(TypedDict):
    step_id: int
    goal: str
    code: str
    stdout: str
    error: str | None
    charts: list[str]
    critic_verdict: str  # "pass" | "retry" | "replan"
    critic_feedback: str
    attempt: int  # 1-based attempt number for this step


class AgentState(TypedDict):
    question: str
    dataset_path: str
    profile: dict
    plan: list[str]
    current_step: int  # 0-based index into plan
    # append-only, includes failed attempts
    history: Annotated[list[StepRecord], operator.add]
    retry_count: int  # attempts used on current step
    failed_steps: list[int]  # 1-based step ids, matching StepRecord.step_id
    final_report: str | None
    config: dict  # ablation flags, see SPEC §8
    # Not in the spec: scratch space for the attempt in flight. The coder
    # writes code/result_variable, the sandbox adds stdout/error/charts, and
    # the critic turns it into a StepRecord appended to `history`.
    draft: dict
    # Not in the spec: identifies this run, so the sandbox node can find the
    # run's kernel (a live kernel cannot be stored in checkpointed state).
    run_id: str
    # v2: how many times the plan has been revised after a failed step.
    replan_count: int
    # v2: earlier questions answered in the same session, oldest first. Each is
    # {"question", "answer", "variables", "new_columns"}. Empty for a first question.
    previous_turns: list[dict]
    # Not in the spec: numbers in the final report that the grounding check
    # could not trace to a step output, after one regeneration. Read by eval.
    ungrounded_numbers: list[str]


def initial_state(
    question: str, dataset_path: str, config: dict | None = None, run_id: str = "",
    previous_turns: list[dict] | None = None,
) -> AgentState:
    return AgentState(
        question=question,
        dataset_path=dataset_path,
        profile={},
        plan=[],
        current_step=0,
        history=[],
        retry_count=0,
        failed_steps=[],
        final_report=None,
        config=dict(config or {}),
        draft={},
        run_id=run_id,
        replan_count=0,
        previous_turns=list(previous_turns or []),
        ungrounded_numbers=[],
    )


def passed_records(history: list[StepRecord]) -> list[StepRecord]:
    """The passing record of each step (the latest, if several), ordered by step."""
    latest: dict[int, StepRecord] = {}
    for record in history:
        if record["critic_verdict"] == "pass":
            latest[record["step_id"]] = record
    return [latest[step_id] for step_id in sorted(latest)]
