"""Single-page UI (SPEC §7).

    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # `streamlit run` puts app/ on the path, not the project root
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from agent.nodes.reporter import report_body  # noqa: E402
from agent.run import AgentRun, clean_plan  # noqa: E402

RUNS_DIR = ROOT / "runs"
UPLOADS_DIR = RUNS_DIR / "uploads"
DATASETS_DIR = ROOT / "datasets"
UPLOAD_CHOICE = "Upload a CSV"

VERDICT_LABEL = {"pass": "passed", "retry": "retry requested", "replan": "judged not achievable"}


def describe_event(node: str, delta: dict) -> str:
    """One progress line for a finished graph node."""
    if node == "profiler":
        profile = delta.get("profile", {})
        return f"**Profiler**: {profile.get('n_rows', '?')} rows, {len(profile.get('columns', []))} columns"
    if node == "planner":
        steps = "\n".join(f"{i}. {s}" for i, s in enumerate(delta.get("plan", []), 1))
        if delta.get("replan_count"):
            return f"**Planner**: a step failed, so the plan was revised\n\n{steps}"
        return f"**Planner**: {len(delta.get('plan', []))} steps\n\n{steps}"
    if node == "coder":
        return "**Coder**: wrote code"
    if node == "sandbox":
        draft = delta.get("draft", {})
        if draft.get("error"):
            return "**Sandbox**: the code raised an error"
        return f"**Sandbox**: ran, {len(draft.get('stdout', ''))} characters of output"
    if node == "critic":
        record = delta["history"][-1]
        label = VERDICT_LABEL.get(record["critic_verdict"], record["critic_verdict"])
        return f"**Critic**: step {record['step_id']}, attempt {record['attempt']}: {label}"
    if node == "advance":
        if delta.get("failed_steps"):
            return f"**Step {delta['failed_steps'][-1]} failed**, moving on"
        return ""
    if node == "reporter":
        return "**Reporter**: wrote the report"
    return f"**{node}**"


def save_upload(uploaded) -> Path:
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    target = UPLOADS_DIR / Path(uploaded.name).name
    target.write_bytes(uploaded.getvalue())
    return target


def show_result(result: dict) -> None:
    st.divider()
    st.caption(f"Question: {result['question']}")
    st.markdown(report_body(result["final_report"]))

    steps: dict[int, list[dict]] = {}
    for record in result["history"]:
        steps.setdefault(record["step_id"], []).append(record)

    charts = [
        (step_id, chart)
        for step_id, attempts in steps.items()
        if attempts[-1]["critic_verdict"] == "pass"
        for chart in attempts[-1]["charts"]
        if Path(chart).is_file()
    ]
    if charts:
        st.subheader("Charts")
        for step_id, chart in charts:
            st.image(chart, caption=f"Step {step_id}")

    st.subheader("Steps")
    failed = set(result.get("failed_steps", []))
    for step_id, attempts in steps.items():
        last = attempts[-1]
        status = "failed" if step_id in failed else "passed"
        count = "1 attempt" if len(attempts) == 1 else f"{len(attempts)} attempts"
        with st.expander(f"Step {step_id}: {last['goal']} ({status}, {count})"):
            for record in attempts:
                if len(attempts) > 1:
                    st.markdown(f"**Attempt {record['attempt']}**")
                if record["goal"] != last["goal"]:  # an attempt made before the plan was revised
                    st.caption(f"Earlier plan, replaced after it failed: {record['goal']}")
                st.code(record["code"], language="python")
                if record["error"]:
                    st.caption("Error")
                    st.code(record["error"], language=None)
                elif record["stdout"]:
                    st.caption("Output")
                    st.code(record["stdout"], language=None)
                st.caption(f"Critic verdict: {record['critic_verdict']}. {record['critic_feedback']}")


def close_run() -> None:
    """Stop the run kept in the session (and its kernel), if there is one."""
    run = st.session_state.pop("run", None)
    if run is not None:
        run.close()


def advance(label: str, step) -> None:
    """Run one phase of the agent inside a progress box.

    `step(on_event)` is `run.start`, or a call to `run.resume` or `run.ask`.
    Afterwards the run is either waiting for plan approval or has a result.
    The run stays open after a result so that a follow-up can be asked.
    """
    run = st.session_state["run"]
    with st.status(label, expanded=True) as status:
        def on_event(node: str, delta: dict) -> None:
            line = describe_event(node, delta)
            if line:
                status.markdown(line)

        try:
            state = step(on_event)
        except Exception as exc:  # show the reason instead of a stack trace
            close_run()
            status.update(label="Run failed", state="error")
            # kept in the session so it is still shown after the page reruns
            st.session_state["error"] = f"{type(exc).__name__}: {exc}"
            return
        if run.waiting_for_approval:
            status.update(label="Plan ready for review", state="complete", expanded=False)
        else:
            status.update(label="Done", state="complete", expanded=False)
            st.session_state["result"] = state


def show_follow_up() -> None:
    """The follow-up box under a result, while the run's kernel is still open."""
    run = st.session_state["run"]
    st.divider()
    st.subheader("Ask a follow-up")
    st.caption("The data and the results above are still loaded, so a follow-up can build on them.")
    asked = len(st.session_state.get("earlier", []))
    follow_up = st.text_input("Follow-up question", key=f"follow_up_{asked}")
    ask, end = st.columns([1, 5])
    if ask.button("Ask", type="primary"):
        if not follow_up.strip():
            st.error("Enter a follow-up question.")
        else:
            st.session_state.setdefault("earlier", []).append(st.session_state.pop("result"))
            advance("Running...", lambda on_event: run.ask(follow_up.strip(), on_event))
            st.rerun()
    if end.button("End session"):
        close_run()
        st.rerun()


def show_plan_review() -> None:
    """The editable plan of a run that is waiting for approval."""
    run = st.session_state["run"]
    state = run.state()
    done = state["plan"][: state["current_step"]]       # steps that already passed
    remaining = state["plan"][state["current_step"]:]   # steps still to run

    if state.get("replan_count"):
        failed = state["history"][-1]
        st.subheader("Review the revised plan")
        st.warning(
            f"Step {failed['step_id']} failed ({failed['goal']}), so the planner rewrote "
            f"the rest of the plan. Reason: {failed['error'] or failed['critic_feedback']}"
        )
        if done:
            st.markdown("Already completed:\n" + "\n".join(f"{i}. {s}" for i, s in enumerate(done, 1)))
    else:
        st.subheader("Review the plan")
    st.caption("One step per line. Edit, reorder, add or remove steps, then approve.")
    edited = st.text_area(
        "Plan", value="\n".join(remaining), height=40 + 28 * max(len(remaining), 3),
        key=f"plan_{run.run_id}_{state.get('replan_count', 0)}",
    )
    approve, cancel = st.columns([1, 5])
    if approve.button("Approve and run", type="primary"):
        try:
            steps = clean_plan(done + edited.splitlines())
        except ValueError as exc:
            st.error(str(exc))
        else:
            advance("Running...", lambda on_event: run.resume(steps, on_event))
            st.rerun()
    if cancel.button("Cancel"):
        close_run()
        st.rerun()


def main() -> None:
    st.set_page_config(page_title="Data-analysis agent", layout="wide")
    st.title("Self-correcting data-analysis agent")
    st.caption("Ask a question about a CSV. Every number in the answer is traced to the code that produced it.")

    samples = sorted(p.name for p in DATASETS_DIR.glob("*.csv"))
    source = st.selectbox("Dataset", [UPLOAD_CHOICE, *samples])
    uploaded = st.file_uploader("CSV file", type=["csv"]) if source == UPLOAD_CHOICE else None
    question = st.text_area("Question", placeholder="Which region had the highest total sales?")
    review_plan = st.checkbox("Review the plan before it runs", value=True)

    if st.button("Run", type="primary"):
        if source == UPLOAD_CHOICE and uploaded is None:
            st.error("Upload a CSV file or pick one of the sample datasets.")
        elif not question.strip():
            st.error("Enter a question.")
        else:
            csv_path = save_upload(uploaded) if uploaded is not None else DATASETS_DIR / source
            close_run()  # a new question starts a new session
            for key in ("result", "earlier", "error"):
                st.session_state.pop(key, None)
            try:
                run = AgentRun(
                    str(csv_path), question.strip(), runs_dir=str(RUNS_DIR), approve_plan=review_plan
                )
            except Exception as exc:
                st.error(f"{type(exc).__name__}: {exc}")
            else:
                st.session_state["run"] = run
                advance("Planning..." if review_plan else "Running...", run.start)

    if "error" in st.session_state:
        st.error(st.session_state.pop("error"))

    run = st.session_state.get("run")
    reviewing = run is not None and run.waiting_for_approval
    if reviewing or "result" in st.session_state:
        # Earlier questions of the session stay on the page, including while the
        # plan of a follow-up is being reviewed.
        for number, earlier in enumerate(st.session_state.get("earlier", []), start=1):
            with st.expander(f"Earlier question {number}: {earlier['question']}"):
                st.markdown(report_body(earlier["final_report"]))
    if reviewing:
        show_plan_review()
    elif "result" in st.session_state:
        show_result(st.session_state["result"])
        if run is not None:
            show_follow_up()


main()
