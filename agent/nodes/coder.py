"""Coder node (SPEC §5.3): writes pandas code for the current step."""
from __future__ import annotations

import ast
import re

from agent import llm, prompts
from agent.models import CodeOutput
from agent.state import AgentState, passed_records

_FENCE = re.compile(r"^\s*```[a-zA-Z]*\s*\n(.*?)\n?```\s*$", re.DOTALL)


def strip_fences(code: str) -> str:
    """Models sometimes wrap code in markdown fences despite being told not to."""
    match = _FENCE.match(code)
    return (match.group(1) if match else code).strip("\n")


def assigned_names(code: str) -> list[str]:
    """Top-level variable names a piece of code assigns, in first-seen order."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    names: list[str] = []

    def collect(target: ast.AST) -> None:
        if isinstance(target, ast.Name):
            if target.id not in names:
                names.append(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for element in target.elts:
                collect(element)

    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                collect(target)
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            collect(node.target)
    return names


def summarise_previous(history: list[dict]) -> str:
    records = passed_records(history)
    if not records:
        return prompts.NO_PREVIOUS_STEPS
    return "\n\n".join(
        prompts.PREVIOUS_STEP.format(
            step_id=r["step_id"],
            goal=r["goal"],
            variables=", ".join(assigned_names(r["code"])) or "(none)",
            stdout=prompts.truncate(r["stdout"]) or "(no output)",
        )
        for r in records
    )


def build_messages(state: dict) -> list[tuple[str, str]]:
    step_id = state["current_step"] + 1
    failed = sorted(state.get("failed_steps") or [])
    user = prompts.CODER_USER.format(
        failed=prompts.CODER_FAILED_STEPS.format(steps=", ".join(map(str, failed))) if failed else "",
        question=state["question"],
        profile=prompts.format_profile(state["profile"], prompts.CODER_SAMPLE_ROWS),
        earlier=prompts.format_previous_turns(state.get("previous_turns") or []),
        previous=summarise_previous(state["history"]),
        step_id=step_id,
        goal=state["plan"][state["current_step"]],
    )
    if state.get("retry_count", 0) > 0:
        attempts = [r for r in state["history"] if r["step_id"] == step_id]
        if attempts:
            last = attempts[-1]
            problem = "\n".join(p for p in (last["error"], last["critic_feedback"]) if p)
            user += prompts.CODER_RETRY.format(code=last["code"], problem=problem)
    return [("system", prompts.CODER_SYSTEM), ("human", user)]


def coder_node(state: AgentState) -> dict:
    output = llm.structured_call(llm.get_llm(), CodeOutput, build_messages(state))
    return {"draft": {
        "code": strip_fences(output.code),
        "result_variable": output.result_variable.strip(),
    }}
