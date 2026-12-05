"""The web page (SPEC §7).

    streamlit run app/streamlit_app.py

Layout:
- Sidebar: choose the data, preview it, settings, start a new session.
- Main: a short guide for new users, then every question asked so far as a
  list of questions and answers, then the chat box at the bottom.

Each answer has two tabs: the answer itself (with any charts), and "How it was
worked out", which shows every step's code, output and critic verdict like
notebook cells.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # `streamlit run` puts app/ on the path, not the project root
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from agent.nodes.reporter import report_body  # noqa: E402
from agent.run import AgentRun, clean_plan  # noqa: E402

RUNS_DIR = ROOT / "runs"
UPLOADS_DIR = RUNS_DIR / "uploads"
DATASETS_DIR = ROOT / "datasets"

SAMPLE_LABELS = {
    "titanic.csv": "Titanic passengers",
    "superstore.csv": "Superstore sales",
    "seattle_weather.csv": "Seattle weather",
}
EXAMPLE_QUESTIONS = {
    "titanic.csv": [
        "How did the survival rate differ between the three passenger classes?",
        "What was the average age of passengers who survived versus those who did not?",
    ],
    "superstore.csv": [
        "Which region had the highest total sales? Include a bar chart.",
        "Which product category made the most profit?",
    ],
    "seattle_weather.csv": [
        "Which year had the most total precipitation?",
        "How does the average maximum temperature change by month? Plot it.",
    ],
}

VERDICT_LABEL = {"pass": "passed", "retry": "retry requested", "replan": "judged not achievable"}

# Streamlit shows "Press Ctrl+Enter to submit" under text boxes. The buttons do
# the same job, so the hint is hidden.
HIDE_INPUT_HINTS = "<style>[data-testid='InputInstructions'] { display: none; }</style>"


# ---------------------------------------------------------------- helpers

def describe_event(node: str, delta: dict) -> str:
    """One progress line for a finished graph node."""
    if node == "profiler":
        profile = delta.get("profile", {})
        return f"**Reading the data**: {profile.get('n_rows', '?')} rows, {len(profile.get('columns', []))} columns"
    if node == "planner":
        steps = "\n".join(f"{i}. {s}" for i, s in enumerate(delta.get("plan", []), 1))
        if delta.get("replan_count"):
            return f"**Planning**: a step failed, so the plan was revised\n\n{steps}"
        return f"**Planning**: {len(delta.get('plan', []))} steps\n\n{steps}"
    if node == "coder":
        return "**Writing code** for the next step"
    if node == "sandbox":
        draft = delta.get("draft", {})
        return "**Running the code**: it raised an error" if draft.get("error") else "**Running the code**: done"
    if node == "critic":
        record = delta["history"][-1]
        label = VERDICT_LABEL.get(record["critic_verdict"], record["critic_verdict"])
        return f"**Checking the result** of step {record['step_id']} (attempt {record['attempt']}): {label}"
    if node == "advance" and delta.get("failed_steps"):
        return f"**Step {delta['failed_steps'][-1]} failed**, moving on"
    if node == "reporter":
        return "**Writing the answer**"
    return ""


def friendly_error(exc: Exception) -> str:
    """A message a person can act on, instead of a stack trace."""
    text = str(exc)
    if type(exc).__name__ == "RateLimitError":
        if "per day" in text:
            return ("Groq's daily token limit for this model has been reached. Try again tomorrow, "
                    "or set GROQ_MODEL in .env to another model and restart the app.")
        return "Groq's per-minute limit was reached. Wait a minute, then ask again."
    return f"Something went wrong: {type(exc).__name__}: {text}"


def save_upload(uploaded) -> Path:
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    target = UPLOADS_DIR / Path(uploaded.name).name
    target.write_bytes(uploaded.getvalue())
    return target


@st.cache_data(show_spinner=False)
def load_preview(path: str, modified: float) -> pd.DataFrame:
    """The CSV for the preview. `modified` makes the cache notice a changed file."""
    return pd.read_csv(path)


def smaller_headings(markdown: str) -> str:
    """The report's headings are level 2; inside an answer they read better smaller."""
    return "\n".join("##### " + line[3:] if line.startswith("## ") else line for line in markdown.splitlines())


def close_run() -> None:
    """Stop the session's run (and its kernel), if there is one."""
    run = st.session_state.pop("run", None)
    if run is not None:
        run.close()


def new_session() -> None:
    close_run()
    st.session_state["log"] = []


def run_phase(label: str, step) -> None:
    """Run one phase of the agent with live progress.

    `step(on_event)` is run.start, run.ask or run.resume. Afterwards the run is
    either waiting for plan review, or finished with its result added to the log.
    """
    run = st.session_state["run"]
    with st.status(label, expanded=True) as status:
        def on_event(node: str, delta: dict) -> None:
            line = describe_event(node, delta)
            if line:
                status.markdown(line)

        try:
            state = step(on_event)
        except Exception as exc:
            close_run()
            status.update(label="Stopped", state="error")
            st.session_state["error"] = friendly_error(exc)
            return
        if run.waiting_for_approval:
            status.update(label="The plan is ready for your review", state="complete", expanded=False)
        else:
            status.update(label="Answered", state="complete", expanded=False)
            st.session_state["log"].append(state)


# ---------------------------------------------------------------- sidebar

def choose_data() -> Path | None:
    """Upload a CSV, or fall back to a sample dataset. Returns its path, or None."""
    st.sidebar.header("1. Your data")
    uploaded = st.sidebar.file_uploader(
        "Upload a CSV file", type=["csv"],
        help="Any table saved as CSV: sales, survey answers, sensor readings and so on.",
    )
    if uploaded is not None:
        path = save_upload(uploaded)
        st.sidebar.caption(f"Using your file **{uploaded.name}**. Remove it to go back to the samples.")
    else:
        st.sidebar.markdown("**No file to hand? Try a sample:**")
        samples = sorted(p.name for p in DATASETS_DIR.glob("*.csv"))
        choice = st.sidebar.radio(
            "Sample dataset", samples, label_visibility="collapsed",
            format_func=lambda name: SAMPLE_LABELS.get(name, name),
        )
        path = DATASETS_DIR / choice

    try:
        df = load_preview(str(path), path.stat().st_mtime)
    except Exception as exc:  # an unreadable upload
        st.sidebar.error(f"Could not read this file as a CSV: {exc}")
        return None
    with st.sidebar.expander(f"Preview: {len(df):,} rows, {df.shape[1]} columns"):
        st.dataframe(df.head(10), hide_index=True)
        st.caption("Columns: " + ", ".join(map(str, df.columns)))
    return path


def settings() -> bool:
    """Settings and the session controls. Returns whether to review plans."""
    st.sidebar.header("2. Settings")
    review = st.sidebar.toggle(
        "Review the plan before it runs", value=True,
        help="The agent shows the steps it intends to take, so you can edit them before any code "
             "runs. Shorter plans also use fewer tokens.",
    )
    st.sidebar.header("Session")
    asked = len(st.session_state["log"])
    st.sidebar.caption(
        f"{asked} question{'s' if asked != 1 else ''} answered. Follow-up questions can build on "
        "earlier answers." if asked else "No questions yet."
    )
    if st.sidebar.button("Start a new session", disabled=not asked and "run" not in st.session_state):
        new_session()
        st.rerun()
    return review


# ---------------------------------------------------------------- main area

def show_guide(dataset: Path | None) -> None:
    """Shown before the first question: how to use the page, and example questions."""
    st.markdown(
        "#### How it works\n"
        "1. **Upload your CSV** in the sidebar, or try one of the sample datasets.\n"
        "2. **Ask a question** in plain English in the box at the bottom, then press Enter.\n"
        "3. **Check the plan** the agent proposes. Edit it if you like, then approve it.\n"
        "4. **Read the answer.** Every number in it comes from code that ran on your data. "
        "Open *How it was worked out* to see that code and its output."
    )
    examples = EXAMPLE_QUESTIONS.get(dataset.name, []) if dataset else []
    if examples:
        st.markdown("**Or try an example:**")
        for i, example in enumerate(examples):
            if st.button(example, key=f"example_{i}"):
                st.session_state["pending"] = example
                st.rerun()


def show_work(result: dict) -> None:
    """Every step's code, output and critic verdict, like notebook cells."""
    steps: dict[int, list[dict]] = {}
    for record in result["history"]:
        steps.setdefault(record["step_id"], []).append(record)
    failed = set(result.get("failed_steps", []))
    for step_id, attempts in steps.items():
        last = attempts[-1]
        status = "failed" if step_id in failed else "passed"
        count = "1 attempt" if len(attempts) == 1 else f"{len(attempts)} attempts"
        st.markdown(f"**Step {step_id}: {last['goal']}**  \n:gray[{status}, {count}]")
        for record in attempts:
            if len(attempts) > 1:
                st.caption(f"Attempt {record['attempt']}")
            if record["goal"] != last["goal"]:  # an attempt made before the plan was revised
                st.caption(f"Earlier plan, replaced after it failed: {record['goal']}")
            st.code(record["code"], language="python")
            if record["error"]:
                st.code(record["error"], language=None)
            elif record["stdout"]:
                st.code(record["stdout"], language=None)
            st.caption(f"Critic: {record['critic_verdict']}. {record['critic_feedback']}")
        st.divider()


def show_answer(result: dict, expanded: bool) -> None:
    """One question and its answer: the question is the title, the answer opens below it."""
    with st.expander(f"**{result['question']}**", expanded=expanded):
        answer_tab, work_tab = st.tabs(["Answer", "How it was worked out"])
        with answer_tab:
            st.markdown(smaller_headings(report_body(result["final_report"] or "No answer was produced.")))
            for record in result["history"]:
                if record["critic_verdict"] == "pass":
                    for chart in record["charts"]:
                        if Path(chart).is_file():
                            st.image(chart, caption=f"Chart from step {record['step_id']}")
        with work_tab:
            show_work(result)


def show_plan_review() -> None:
    """The plan of a run that is waiting for approval, as an editable form."""
    run = st.session_state["run"]
    state = run.state()
    done = state["plan"][: state["current_step"]]       # steps that already passed
    remaining = state["plan"][state["current_step"]:]   # steps still to run

    question_line = f"**{state['question']}**"
    box = st.empty()  # holds the form, so it can be cleared once the plan is approved
    with box.container(border=True):
        st.markdown(question_line)
        if state.get("replan_count"):
            failed = state["history"][-1]
            st.subheader("Review the revised plan")
            st.warning(
                f"Step {failed['step_id']} failed ({failed['goal']}), so the agent rewrote the rest "
                f"of the plan. Reason: {failed['error'] or failed['critic_feedback']}"
            )
            if done:
                st.markdown("Already done:\n" + "\n".join(f"{i}. {s}" for i, s in enumerate(done, 1)))
        else:
            st.subheader("Review the plan")
        st.caption(
            "These are the steps the agent will take, one per line. Edit, remove or add steps, "
            "then approve. You can switch this review off in the sidebar."
        )
        with st.form(f"plan_{run.run_id}_{len(run.turns)}_{state.get('replan_count', 0)}", border=False):
            edited = st.text_area(
                "Plan", value="\n".join(remaining), height=40 + 28 * max(len(remaining), 3),
                label_visibility="collapsed",
            )
            approve, cancel = st.columns([1, 4])
            approved = approve.form_submit_button("Approve and run", type="primary")
            cancelled = cancel.form_submit_button("Cancel this question")

    if approved:
        try:
            steps = clean_plan(done + edited.splitlines())
        except ValueError as exc:
            st.error(str(exc))
            return
        box.empty()  # replace the form with the live progress
        st.markdown(question_line)
        run_phase("Running the plan...", lambda on_event: run.resume(steps, on_event))
        st.rerun()
    if cancelled:
        # Cancelling a follow-up keeps the session; cancelling a first question ends it.
        if run.turns:
            run.cancel_question()
        else:
            close_run()
        st.rerun()


def main() -> None:
    st.set_page_config(page_title="Data-analysis agent", layout="wide")
    st.markdown(HIDE_INPUT_HINTS, unsafe_allow_html=True)
    st.session_state.setdefault("log", [])

    dataset = choose_data()
    review = settings()

    # Switching to different data starts a new session.
    if dataset is not None and st.session_state.get("dataset") not in (None, str(dataset)):
        new_session()
    if dataset is not None:
        st.session_state["dataset"] = str(dataset)

    st.title("Data-analysis agent")
    st.caption("Ask questions about a CSV in plain English. Every number in an answer comes from code "
               "that actually ran on the data, and you can see that code.")

    run = st.session_state.get("run")
    reviewing = run is not None and run.waiting_for_approval
    log = st.session_state["log"]

    if not log and not reviewing:
        show_guide(dataset)
    for number, result in enumerate(log, start=1):
        show_answer(result, expanded=number == len(log) and not reviewing)

    if "error" in st.session_state:
        st.error(st.session_state.pop("error"))

    if dataset is None:
        placeholder = "Upload a readable CSV in the sidebar first"
    elif reviewing:
        placeholder = "Approve or cancel the plan above first"
    elif log:
        placeholder = "Ask a follow-up, or another question about this data"
    else:
        placeholder = "Ask a question about your data, then press Enter"
    typed = st.chat_input(placeholder, disabled=dataset is None or reviewing)
    question = (typed or st.session_state.pop("pending", None) or "").strip()

    if question and dataset is not None and not reviewing:
        st.markdown(f"**{question}**")
        label = "Planning..." if review else "Working on it..."
        if run is None:
            try:
                run = AgentRun(str(dataset), question, runs_dir=str(RUNS_DIR), approve_plan=review)
            except Exception as exc:
                st.session_state["error"] = friendly_error(exc)
                st.rerun()
            st.session_state["run"] = run
            run_phase(label, run.start)
        else:
            run.approve_plan = review
            run_phase(label, lambda on_event: run.ask(question, on_event))
        st.rerun()

    if reviewing:
        show_plan_review()


main()
