"""Run the agent on one question.

`run_agent()` answers a question in one go. `AgentRun` does the same but can
stop after planning so a person can approve or edit the plan, and can take
follow-up questions in the same kernel (both used by the UI).

    python -m agent.run --csv datasets/titanic.csv --question "What fraction of female passengers survived?"

Each run gets its own directory under runs/ holding charts/ and report.md.
"""
from __future__ import annotations

import argparse
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Callable

from agent import llm
from agent.graph import build_graph
from agent.models import MAX_PLAN_STEPS
from agent.nodes.coder import assigned_names
from agent.nodes.critic import created_columns
from agent.nodes.reporter import report_body
from agent.nodes.sandbox_node import SANDBOXES
from agent.state import initial_state, passed_records
from sandbox.kernel import KernelSandbox

RECURSION_LIMIT = 150  # 6 steps x 3 attempts x 4 nodes, with headroom


def clean_plan(steps: list[str]) -> list[str]:
    """Tidy a plan edited by a person: drop blank lines and "1." style numbering."""
    cleaned = []
    for step in steps:
        text = step.strip()
        number, dot, rest = text.partition(".")
        if dot and number.strip().isdigit():
            text = rest.strip()
        if text:
            cleaned.append(text)
    if not 1 <= len(cleaned) <= MAX_PLAN_STEPS:
        raise ValueError(f"A plan needs between 1 and {MAX_PLAN_STEPS} steps; got {len(cleaned)}.")
    return cleaned


class AgentRun:
    """A session on one CSV: a first question, then any number of follow-ups.

    Owns the kernel until `close()`, so variables from one question are still
    there for the next.

        run = AgentRun("data.csv", "question?", approve_plan=True)
        state = run.start()                 # stops after planning
        if run.waiting_for_approval:
            state = run.resume(edited_plan) # or run.resume() to accept the plan
        state = run.ask("a follow-up?")     # same kernel, earlier answers as context
        run.close()

    Without approve_plan, `start()` and `ask()` run straight through to the report.
    """

    def __init__(
        self,
        csv_path: str,
        question: str,
        config: dict | None = None,
        runs_dir: str = "runs",
        approve_plan: bool = False,
        callbacks: list | None = None,
    ):
        self.csv = Path(csv_path).resolve()
        if not self.csv.is_file():
            raise FileNotFoundError(f"CSV not found: {self.csv}")
        llm.get_llm()  # fail on a missing key or model before starting a kernel

        self.run_id = f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
        self.session_dir = (Path(runs_dir) / self.run_id).resolve()
        self.run_dir = self.session_dir  # folder of the current question
        self.run_dir.mkdir(parents=True)

        self.config = dict(config or {})
        self.callbacks = callbacks
        self.first_question = question
        self.turns: list[dict] = []  # finished questions, as shown to later ones
        self.graph = build_graph()
        # Whether to pause after planning. Read on every call, so it can be
        # changed between questions of the same session.
        self.approve_plan = approve_plan
        self.graph_config: dict = {}
        self._turn_open = False  # a question has been started and not yet finished

        self.sandbox = KernelSandbox(str(self.csv), str(self.run_dir)).start()
        SANDBOXES[self.run_id] = self.sandbox  # where the sandbox node looks it up

    def start(self, on_event: Callable[[str, dict], None] | None = None) -> dict:
        """Answer the first question: run to the report, or until the plan needs approval."""
        if self.graph_config:
            raise RuntimeError("This run has already started; use ask() for a follow-up.")
        return self._begin(self.first_question, on_event)

    def ask(self, question: str, on_event: Callable[[str, dict], None] | None = None) -> dict:
        """Answer a follow-up question in the same kernel."""
        if not self.graph_config or self._turn_open:
            raise RuntimeError("Finish the current question before asking a follow-up.")
        # Each follow-up gets its own folder, so its charts do not overwrite earlier ones.
        self.run_dir = self.session_dir / f"q{len(self.turns) + 1}"
        self.sandbox.set_workdir(str(self.run_dir))
        return self._begin(question, on_event)

    def resume(
        self, plan: list[str] | None = None,
        on_event: Callable[[str, dict], None] | None = None,
    ) -> dict:
        """Continue a run that is waiting for approval, optionally with an edited plan."""
        if not self.waiting_for_approval:
            raise RuntimeError("This run is not waiting for plan approval.")
        if plan is not None:
            self.graph.update_state(self.graph_config, {"plan": clean_plan(plan)})
        return self._advance(None, on_event)

    def cancel_question(self) -> None:
        """Drop a follow-up that is waiting for plan review; the session carries on."""
        if not self.waiting_for_approval or not self.turns:
            raise RuntimeError("There is no paused follow-up to cancel.")
        self.graph_config, self.run_dir = self._last_finished
        self._turn_open = False

    @property
    def waiting_for_approval(self) -> bool:
        """True while the graph is paused with nodes still to run."""
        return bool(self.graph_config) and bool(self.graph.get_state(self.graph_config).next)

    def state(self) -> dict:
        values = dict(self.graph.get_state(self.graph_config).values) if self.graph_config else {}
        values["run_dir"] = str(self.run_dir)
        return values

    def close(self) -> dict:
        """Shut the kernel down and return the state of the last question."""
        final = self.state()
        SANDBOXES.pop(self.run_id, None)
        self.sandbox.shutdown()
        return final

    def _begin(self, question: str, on_event) -> dict:
        # One graph thread per question: its own plan and history, same kernel.
        self.graph_config = {
            "configurable": {"thread_id": f"{self.run_id}-q{len(self.turns) + 1}"},
            "recursion_limit": RECURSION_LIMIT,
        }
        if self.callbacks:
            self.graph_config["callbacks"] = self.callbacks
        self._turn_open = True
        state = initial_state(question, str(self.csv), self.config, self.run_id, self.turns)
        return self._advance(state, on_event)

    def _advance(self, graph_input, on_event) -> dict:
        # Passing None as the input tells LangGraph to continue from the checkpoint.
        pause = ["planner"] if self.approve_plan else None
        updates = self.graph.stream(
            graph_input, self.graph_config, stream_mode="updates", interrupt_after=pause
        )
        for update in updates:
            for node, delta in update.items():
                if on_event and not node.startswith("__"):  # skip the "__interrupt__" marker
                    on_event(node, delta or {})
        state = self.state()
        if not self.waiting_for_approval:
            self._finish_turn(state)
        return state

    def _finish_turn(self, state: dict) -> None:
        """Save the report and remember this question for any follow-up."""
        self._turn_open = False
        self._last_finished = (dict(self.graph_config), self.run_dir)  # used by cancel_question
        report = state.get("final_report") or ""
        if report:
            (self.run_dir / "report.md").write_text(report, encoding="utf-8")
        passed = passed_records(state["history"])
        variables: list[str] = []
        new_columns: set[str] = set()
        for record in passed:
            variables += [name for name in assigned_names(record["code"]) if name not in variables]
            new_columns |= created_columns(record["code"])
        self.turns.append({
            "question": state["question"],
            "answer": report_body(report),
            "variables": variables,
            "new_columns": sorted(new_columns),
        })


def run_agent(
    csv_path: str,
    question: str,
    config: dict | None = None,
    runs_dir: str = "runs",
    on_event: Callable[[str, dict], None] | None = None,
    callbacks: list | None = None,
) -> dict:
    """Answer one question without pausing and return the final state, plus `run_dir`.

    `on_event(node_name, state_update)` is called after every node finishes.
    `callbacks` are LangChain callback handlers (the evaluation uses one to
    count tokens); they see every LLM call made inside the graph.
    """
    run = AgentRun(csv_path, question, config, runs_dir, callbacks=callbacks)
    try:
        run.start(on_event)
    finally:
        final = run.close()
    return final


def _print_event(node: str, delta: dict) -> None:
    detail = ""
    if node == "profiler":
        profile = delta.get("profile", {})
        detail = f"{profile.get('n_rows', '?')} rows, {len(profile.get('columns', []))} columns"
    elif node == "planner":
        if delta.get("replan_count"):
            detail = "a step failed, plan revised:"
        detail += "\n" + "\n".join(f"    {i}. {s}" for i, s in enumerate(delta.get("plan", []), 1))
    elif node == "sandbox":
        draft = delta.get("draft", {})
        detail = "error" if draft.get("error") else f"ok, {len(draft.get('stdout', ''))} chars of output"
    elif node == "critic":
        record = delta["history"][-1]
        detail = f"step {record['step_id']} attempt {record['attempt']}: {record['critic_verdict']}"
    print(f"[{node}] {detail}", file=sys.stderr, flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Answer a question about a CSV.")
    parser.add_argument("--csv", required=True, help="path to the CSV file")
    parser.add_argument("--question", required=True)
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--quiet", action="store_true", help="do not print node progress")
    args = parser.parse_args(argv)

    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")

    try:
        final = run_agent(
            args.csv, args.question, runs_dir=args.runs_dir,
            on_event=None if args.quiet else _print_event,
        )
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(final["final_report"])
    print(f"Report saved to {Path(final['run_dir']) / 'report.md'}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
