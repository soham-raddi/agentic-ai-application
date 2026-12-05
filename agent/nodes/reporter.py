"""Reporter node (SPEC §5.7).

The LLM writes only the answer and the supporting numbers. Charts, the
per-step code sections and the failed-step notice are assembled here in
plain Python, so the code shown is exactly the code that ran.

After generation the body goes through the deterministic grounding check.
Ungrounded numbers trigger one regeneration; if any remain, a warning that
lists them is added to the report.
"""
from __future__ import annotations

from pathlib import Path

from agent import grounding, llm, prompts
from agent.state import AgentState, passed_records

REPORT_STDOUT_MAX_CHARS = 2000
CHARTS_HEADING = "## Charts"
CODE_HEADING = "## Code"


def _step_body(record: dict) -> str:
    if record["error"]:
        return f"THIS STEP RAISED AN ERROR:\n{record['error']}"
    return prompts.truncate(record["stdout"], REPORT_STDOUT_MAX_CHARS) or "(no output)"


def build_messages(state: dict) -> list[tuple[str, str]]:
    records = passed_records(state["history"])
    steps = "\n\n".join(
        prompts.REPORTER_STEP.format(step_id=r["step_id"], goal=r["goal"], body=_step_body(r))
        for r in records
    ) or "(no step produced usable output)"
    failed = ", ".join(f"step {i}" for i in sorted(state.get("failed_steps", []))) or "none"
    user = prompts.REPORTER_USER.format(
        question=state["question"],
        plan="\n".join(f"{i}. {goal}" for i, goal in enumerate(state["plan"], start=1)),
        steps=steps,
        failed=failed,
    )
    return [("system", prompts.REPORTER_SYSTEM), ("human", user)]


def _fenced(text: str, language: str = "") -> str:
    fence = "```"
    while fence in text:
        fence += "`"
    return f"{fence}{language}\n{text.rstrip()}\n{fence}"


def report_body(report: str) -> str:
    """The prose part of an assembled report: everything before charts and code."""
    cut = len(report)
    for heading in (CHARTS_HEADING, CODE_HEADING):
        index = report.find("\n" + heading + "\n")
        if index != -1:
            cut = min(cut, index)
    return report[:cut].rstrip() + "\n"


def assemble_report(body: str, state: dict, ungrounded: list[str] | None = None) -> str:
    """LLM-written body + deterministic warning, failed-step notice, charts and code."""
    records = passed_records(state["history"])
    parts = [body.strip()]
    if ungrounded:
        parts.append(grounding.warning(ungrounded))

    failed = sorted(state.get("failed_steps", []))
    if failed:
        lines = ["## Failed steps", ""]
        for step_id in failed:
            goal = state["plan"][step_id - 1]
            lines.append(f"- **Step {step_id} failed** and its output was not used: {goal}")
        parts.append("\n".join(lines))

    charts = [(r["step_id"], Path(chart).name) for r in records for chart in r["charts"]]
    if charts:
        lines = [CHARTS_HEADING, ""]
        lines += [f"![Step {step_id} chart](charts/{name})" for step_id, name in charts]
        parts.append("\n".join(lines))

    if records:
        lines = [CODE_HEADING]
        for r in records:
            attempts = "1 attempt" if r["attempt"] == 1 else f"{r['attempt']} attempts"
            lines += [
                "",
                f"<details><summary>Step {r['step_id']}: {r['goal']} ({attempts})</summary>",
                "",
                _fenced(r["code"], "python"),
                "",
                "Output:",
                "",
                _fenced(r["error"] or r["stdout"] or "(no output)"),
                "",
                "</details>",
            ]
        parts.append("\n".join(lines))

    return "\n\n".join(parts) + "\n"


def _text(response) -> str:
    return response.content if hasattr(response, "content") else str(response)


def reporter_node(state: AgentState) -> dict:
    model = llm.get_llm()
    messages = build_messages(state)
    body = _text(model.invoke(messages))

    # Numbers may come from a passed step's output or from the question itself.
    # In a follow-up they may also repeat a number from an earlier answer.
    sources = [r["stdout"] for r in passed_records(state["history"])] + [state["question"]]
    sources += [turn["answer"] for turn in state.get("previous_turns") or []]
    ungrounded = grounding.ungrounded_numbers(body, sources)
    if ungrounded:
        retry = messages + [
            ("ai", body),
            ("human", prompts.REPORTER_REGENERATE.format(numbers=", ".join(ungrounded))),
        ]
        body = _text(model.invoke(retry))
        ungrounded = grounding.ungrounded_numbers(body, sources)

    return {
        "final_report": assemble_report(body, state, ungrounded),
        "ungrounded_numbers": ungrounded,
    }
