"""Critic node (SPEC §5.5): deterministic checks, then an LLM check.

Layer 1 always runs. Layer 2 runs only if layer 1 passes and config
`llm_critic` is true. `critic_feedback` is prefixed with `[det]` or `[llm]`
to record which layer produced the verdict.

Config flags (all default True): `critic` (False = pass everything, the
`no_critic` ablation), `llm_critic`, and `replan` (read by the router: False
means a failed step is never replanned).
"""
from __future__ import annotations

import ast
import re

import pandas as pd

from agent import llm, prompts
from agent.models import CriticVerdict
from agent.nodes.coder import summarise_previous
from agent.state import AgentState, StepRecord, passed_records

CRITIC_STDOUT_MAX_CHARS = 2000

_PERCENT = re.compile(r"(?<![\w.])(\d+(?:,\d{3})*(?:\.\d+)?)\s*%")

# The two sanity checks below are wrong for steps that measure a change:
# growth can exceed 100 %, and a difference of non-negative values can be
# negative. Skip them when the goal is about change.
_CHANGE_WORDS = re.compile(
    r"chang|growth|grow|grew|increas|decreas|differ|drop|declin|delta|"
    r"versus|\bvs\b|compar|gain|loss|\bnet\b|margin|profit|ratio|relative",
    re.IGNORECASE,
)


# -- column checks -----------------------------------------------------------

def _literal_strings(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, (ast.List, ast.Tuple)):
        return [e.value for e in node.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
    return []


def _df_column_refs(code: str) -> tuple[list[str], set[str]]:
    """(columns read from `df`, columns assigned on `df`) as written in the code."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return [], set()
    used: list[str] = []
    created: set[str] = set()
    for node in ast.walk(tree):
        if not (isinstance(getattr(node, "value", None), ast.Name) and node.value.id == "df"):
            continue
        if isinstance(node, ast.Subscript):
            names = _literal_strings(node.slice)
            if isinstance(node.ctx, ast.Store):
                created.update(names)
            elif isinstance(node.ctx, ast.Load):
                used.extend(names)
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
            # df.col access; skip real DataFrame attributes such as df.groupby
            if not hasattr(pd.DataFrame, node.attr):
                used.append(node.attr)
    return used, created


def created_columns(code: str) -> set[str]:
    """Columns the code adds to `df` (assignments such as df["year"] = ...)."""
    return _df_column_refs(code)[1]


def unknown_columns(code: str, known: set[str]) -> list[str]:
    """Column names the code reads from `df` that are not known to exist."""
    used, created = _df_column_refs(code)
    unknown: list[str] = []
    for name in used:
        if name not in known and name not in created and name not in unknown:
            unknown.append(name)
    return unknown


# -- layer 1 -----------------------------------------------------------------

def deterministic_check(state: dict) -> str | None:
    """Return a problem description if the attempt must be retried, else None."""
    draft = state["draft"]
    profile = state.get("profile") or {}
    goal = state["plan"][state["current_step"]]

    if draft.get("timed_out"):
        return f"The code timed out. {draft.get('error') or ''}".strip()
    if draft.get("error"):
        return f"The code raised an error:\n{draft['error']}"

    stdout = draft.get("stdout", "")
    if not stdout.strip():
        return "The code printed nothing. print() the result of this step."

    info = draft.get("result_info") or {}
    variable = draft.get("result_variable", "")
    if info.get("empty"):
        return (
            f"The result variable `{variable}` is an empty {info.get('type', 'object')}. "
            "A filter or join probably matched no rows; check the values you filter on."
        )
    if info.get("all_nan"):
        return f"The result variable `{variable}` contains only NaN values."

    columns = [c["name"] for c in profile.get("columns", [])]
    if columns:
        known = set(columns)
        for record in passed_records(state["history"]):
            known |= _df_column_refs(record["code"])[1]  # columns earlier steps added to df
        for turn in state.get("previous_turns") or []:
            known |= set(turn["new_columns"])  # and columns added by earlier questions
        unknown = unknown_columns(draft.get("code", ""), known)
        if unknown:
            return (
                f"The code uses column(s) that do not exist in df: {', '.join(map(repr, unknown))}. "
                f"Valid columns are: {', '.join(map(repr, columns))}."
            )

    if not _CHANGE_WORDS.search(goal):
        over = [m for m in _PERCENT.findall(stdout) if float(m.replace(",", "")) > 100.0001]
        if over:
            return (
                f"The output contains a percentage above 100 ({over[0]}%), which is not "
                "plausible for this step. Check the numerator and denominator."
            )
        non_negative = {
            c["name"] for c in profile.get("columns", []) if c.get("min") is not None and c["min"] >= 0
        }
        for name, minimum in (info.get("mins") or {}).items():
            if name in non_negative and minimum < 0:
                return (
                    f"The result has a negative value ({minimum:g}) in column {name!r}, "
                    "but that column is never negative in the data."
                )
    return None


# -- layer 2 -----------------------------------------------------------------

def llm_check(state: dict) -> CriticVerdict:
    draft = state["draft"]
    messages = [
        ("system", prompts.CRITIC_SYSTEM),
        ("human", prompts.CRITIC_USER.format(
            question=state["question"],
            # so the critic can spot a step that contradicts an earlier one
            previous=summarise_previous(state["history"]),
            goal=state["plan"][state["current_step"]],
            code=draft.get("code", ""),
            stdout=prompts.truncate(draft.get("stdout", ""), CRITIC_STDOUT_MAX_CHARS),
        )),
    ]
    return llm.structured_call(llm.get_llm(), CriticVerdict, messages)


# -- node ----------------------------------------------------------------------

def record_from_draft(state: dict, verdict: str, feedback: str) -> StepRecord:
    draft = state["draft"]
    return StepRecord(
        step_id=state["current_step"] + 1,
        goal=state["plan"][state["current_step"]],
        code=draft.get("code", ""),
        stdout=draft.get("stdout", ""),
        error=draft.get("error"),
        charts=list(draft.get("charts", [])),
        critic_verdict=verdict,
        critic_feedback=feedback,
        attempt=state.get("retry_count", 0) + 1,
    )


def judge(state: dict) -> tuple[str, str]:
    """(verdict, feedback) for the attempt in `state['draft']`."""
    config = state.get("config") or {}
    if not config.get("critic", True):
        return "pass", "[det] critic disabled"

    problem = deterministic_check(state)
    if problem:
        return "retry", f"[det] {problem}"

    if not config.get("llm_critic", True):
        return "pass", "[det] passed deterministic checks"

    try:
        verdict = llm_check(state)
    except RuntimeError as exc:
        # A critic that cannot answer must not sink a step that passed layer 1.
        return "pass", f"[det] passed deterministic checks; LLM critic unavailable ({exc})"

    feedback = f"[llm] {verdict.reason.strip()}"
    if verdict.verdict != "pass" and verdict.fix_hint.strip():
        feedback += f" Fix: {verdict.fix_hint.strip()}"
    return verdict.verdict, feedback


def critic_node(state: AgentState) -> dict:
    verdict, feedback = judge(state)
    return {
        "history": [record_from_draft(state, verdict, feedback)],
        "retry_count": state.get("retry_count", 0) + 1,
    }
