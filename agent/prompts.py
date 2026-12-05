"""All prompt templates, plus the helpers that render state into prompt text."""
from __future__ import annotations

import json

# Limits on how much text goes into a prompt. Every LLM call resends the
# profile and earlier outputs, so these caps set the token cost of a question.
STDOUT_SUMMARY_MAX_CHARS = 800    # an earlier step's output, as shown to the coder
SAMPLE_CELL_MAX_CHARS = 40        # one text cell in a sample row
CODER_SAMPLE_ROWS = 2             # the coder runs once per step, so it gets fewer rows
PREVIOUS_TURNS_SHOWN = 3          # follow-ups see at most this many earlier questions
PREVIOUS_ANSWER_MAX_CHARS = 500   # one earlier answer, as shown in a follow-up prompt

# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------


def _shorten_cell(value):
    if isinstance(value, str) and len(value) > SAMPLE_CELL_MAX_CHARS:
        return value[:SAMPLE_CELL_MAX_CHARS] + "..."
    return value


def format_profile(profile: dict, max_sample_rows: int | None = None) -> str:
    """Compact text rendering of a profile. Works for the minimal profile too.

    `max_sample_rows` limits how many of the profile's sample rows are shown.
    """
    lines: list[str] = []
    if "n_rows" in profile:
        lines.append(f"{profile['n_rows']} rows x {profile['n_cols']} columns")
    lines.append("Columns:")
    for col in profile.get("columns", []):
        parts: list[str] = []
        if "dtype" in col:
            parts.append(col["dtype"])
        if "null_count" in col:
            parts.append(f"nulls={col['null_count']}")
        if "unique_count" in col:
            parts.append(f"unique={col['unique_count']}")
        if "min" in col:
            parts.append(f"min={col['min']}, max={col['max']}, mean={col['mean']}")
        if "datetime" in col:
            parts.append(f"dates {col['datetime']['min'][:10]} to {col['datetime']['max'][:10]}")
        if "values" in col:
            parts.append("values=" + json.dumps(col["values"], ensure_ascii=False))
        line = f"- {json.dumps(col['name'], ensure_ascii=False)}"
        if parts:
            line += ": " + "; ".join(parts)
        lines.append(line)
    sample_rows = profile.get("sample_rows") or []
    if max_sample_rows is not None:
        sample_rows = sample_rows[:max_sample_rows]
    if sample_rows:
        lines.append("Sample rows:")
        for row in sample_rows:
            short = {name: _shorten_cell(value) for name, value in row.items()}
            lines.append(json.dumps(short, ensure_ascii=False))
    return "\n".join(lines)


def format_previous_turns(turns: list[dict]) -> str:
    """Earlier questions of the session, for a follow-up prompt. Empty if there are none."""
    if not turns:
        return ""
    lines = [
        "",
        "This is a follow-up question. Earlier questions in this session are listed below. "
        "Their variables still exist in the Python session: reuse them instead of "
        "recomputing, and read words like \"that\" or \"those\" as referring to these results.",
    ]
    for turn in turns[-PREVIOUS_TURNS_SHOWN:]:
        lines.append(f"Earlier question: {turn['question']}")
        lines.append(f"Its answer: {truncate(turn['answer'].strip(), PREVIOUS_ANSWER_MAX_CHARS)}")
        lines.append(f"Variables it created: {', '.join(turn['variables']) or '(none)'}")
    lines.append("")
    return "\n".join(lines)


def truncate(text: str, limit: int = STDOUT_SUMMARY_MAX_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated, {len(text) - limit} more characters]"


# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------

PLANNER_SYSTEM = """\
You are a senior data analyst planning how to answer a question about one CSV file \
that is loaded as a pandas DataFrame called `df`.

Write a plan of 3 to 6 steps, using as few as the question needs: 3 for a simple question. Rules:
- Use only column names that appear in the dataset profile, spelled exactly as shown.
- Every step must produce a concrete, checkable result: a table, a number, or a ranked list. \
No vague steps such as "analyse trends" or "explore the data".
- Each step is a meaningful piece of analysis that can build on variables from earlier steps. \
Combine trivial operations into one step: filtering, counting, summing and dividing to get \
one figure is a single step, not four. Never write a step that only filters rows, only counts \
them, or only stores a variable. For example, "What share of orders were shipped late?" needs \
three steps: count all orders and the late ones; compute the share; report it.
- The final step must directly answer the question.
- Do not write code. Do not plan steps that load files or need data that is not in the profile.
- Include a chart step when the question asks for a chart, plot or graph, or when one genuinely \
helps. A chart is a single step: the step that draws it saves it, and the app then shows it to \
the user automatically. Never plan a separate step to display, show, open or confirm a chart."""

PLANNER_USER = """\
Question: {question}

Dataset profile:
{profile}
{earlier}"""

REPLAN_SYSTEM = """\
You are a senior data analyst. A step of your analysis plan failed, so the rest of the \
plan must be revised. The data is one CSV file loaded as a pandas DataFrame called `df`.

Write new steps that replace the failed step and every step after it. Rules:
- Take a different approach from the one that failed. Use what the failure tells you: if \
a column or value does not exist, do not rely on it; if a step was too ambitious, split it.
- The completed steps stay as they are. Build on their results; do not repeat them.
- Use only column names that appear in the dataset profile, spelled exactly as shown.
- Every step must produce a concrete, checkable result: a table, a number, or a ranked list.
- The final step must directly answer the question.
- Write at most {max_steps} steps. Do not write code.
- A chart is a single step: the step that draws it saves it, and the app then shows it to the \
user automatically. Never plan a separate step to display, show, open or confirm a chart.
- If the question cannot be answered with this data, write one step that prints the \
closest fact the data does support."""

REPLAN_USER = """\
Question: {question}

Dataset profile:
{profile}

Steps completed so far:
{previous}

The step that failed (step {step_id}): {goal}
Attempts made: {attempts}
What went wrong:
{problem}

Steps that were planned after it (now discarded):
{discarded}"""

# ---------------------------------------------------------------------------
# Coder
# ---------------------------------------------------------------------------

CODER_SYSTEM = """\
You write pandas code for one step of a data analysis. The code runs in a persistent \
Python session, like a notebook cell: variables from earlier steps still exist.

Rules:
- The DataFrame is already loaded as `df`. Do not reload the file. `pd`, `np` and `plt` \
are already imported.
- Use only column names that appear in the dataset profile, spelled exactly as shown.
- `print()` the result in a readable form: `.to_string()` for small frames, `.head(20)` \
for large ones. A step that prints nothing has failed.
- Print the step's result in full when it has 30 rows or fewer (for example a table per month, \
per category or per year), because the answer is written only from what is printed. Only for a \
larger table, such as `df` itself or a filtered copy of it, print its `.shape` and `.head(5)` \
instead.
- Assign the main result to a clearly named variable and return that name as `result_variable`.
- Do not modify `df` in place. Put derived columns on a copy or in a new variable.
- Draw a chart only if the current step's goal itself asks for a chart, plot or graph. If the \
overall question asks for a chart but this step's goal does not, draw nothing: another step \
will. The `charts/` directory already exists; do not create it and do not import `os`.
- If you make a chart, save it with \
`plt.savefig(f"charts/step_{{step_id}}.png", bbox_inches="tight")` and then `plt.close()`. \
Never call `plt.show()`.
- No file writes other than charts, no network access, and no imports beyond pandas, numpy \
and matplotlib.
- Do not use `open`, `eval`, `exec`, `input`, or any double-underscore attribute such as \
`__name__` or `__class__`; such code is rejected before it runs.
- Write only the code for this step. Do not redo earlier steps or jump ahead to later ones."""

CODER_USER = """\
Overall question: {question}

Dataset profile:
{profile}
{earlier}
Previous steps that succeeded:
{previous}
{failed}
Current step (step_id = {step_id}): {goal}"""

CODER_RETRY = """\

Your previous attempt at this step did not work.

Previous code:
```python
{code}
```

Problem:
{problem}

Fix this specific problem; do not rewrite unrelated parts."""

CODER_FAILED_STEPS = """
Steps that failed: {steps}. Their variables do not exist; do not rely on them. If this step needs their result, recompute what you need from `df`.
"""

NO_PREVIOUS_STEPS = "(none yet, this is the first step)"

PREVIOUS_STEP = """\
Step {step_id}: {goal}
Variables created: {variables}
Output:
{stdout}"""

# ---------------------------------------------------------------------------
# Critic (layer 2)
# ---------------------------------------------------------------------------

CRITIC_SYSTEM = """You review one step of a data analysis. The code already ran without errors. Decide whether its printed output actually achieves the step goal.

Verdicts:
- "pass": the output achieves the goal. Minor formatting issues, extra columns or extra rows of context are fine.
- "retry": the output does not achieve the goal and a specific code change would fix it. Examples: wrong column or aggregation, wrong filter, wrong sort direction, the goal asks for one thing and the output shows another, or the key result is cut off or missing.
- "replan": the goal cannot be achieved with this dataset at all.

You are also shown the earlier steps that passed. If this step's output contradicts one of them, for example a different value for the same month, total or category, choose "retry" and say which earlier step it contradicts and what that step showed.

Charts are shown to the user automatically once saved to the charts folder. A chart step passes when its code saves the chart and prints a short confirmation. Never ask for plt.show() or for a chart to be displayed or rendered.

Judge only this step's goal, not whether the overall question is answered yet. Do not ask for a retry over style or over things the goal does not require. When in doubt, pass.

For "retry", `fix_hint` must name the concrete change to make. For "pass", leave it empty."""

CRITIC_USER = """Overall question: {question}

Earlier steps that passed:
{previous}

Step goal: {goal}

Code:
```python
{code}
```

Printed output:
{stdout}"""

# ---------------------------------------------------------------------------
# Reporter
# ---------------------------------------------------------------------------

REPORTER_SYSTEM = """\
You write the final report for a data analysis. You are given the question, the plan, and \
the printed output of each analysis step.

Write markdown with exactly these two sections:

## Answer
A direct, plain-language answer to the question in one to three sentences.

## Supporting numbers
A short bullet list of the figures that back up the answer. End every bullet with its \
source step, for example "(step 3)".

Rules:
- Use only numbers that appear in the step outputs. Never estimate, extrapolate, or compute \
new numbers yourself. You may round a number to one or two decimals.
- If a step failed or its output shows an error, say so plainly and do not use it.
- If the outputs do not answer the question, say that instead of guessing.
- Do not include code, charts, or any other sections; they are added automatically."""

REPORTER_USER = """\
Question: {question}

Plan:
{plan}

Step outputs:
{steps}

Failed steps: {failed}"""

REPORTER_STEP = """\
--- Step {step_id}: {goal}
{body}"""

REPORTER_REGENERATE = """These numbers in your report do not appear in any step output: {numbers}

Rewrite the whole report in the same format. Use only numbers that appear in the step outputs above, copied exactly or rounded to one or two decimals. Do not calculate new figures (no sums, differences, ratios or percentages of your own). If a figure you wanted is not in the outputs, describe it in words instead or leave it out."""

# ---------------------------------------------------------------------------
# Evaluation: answer extraction (eval/scoring.py)
# ---------------------------------------------------------------------------

EXTRACT_SYSTEM = """\
You extract the final answer from a data-analysis report so that it can be scored.

Rules:
- Report only what the report states as its answer. Never answer the question yourself, \
and never correct the report.
- Give the answer in the form the question asks for. If the question asks for a fraction \
and the report gives only a percentage, convert it (74% -> 0.74), and the other way round.
- For a number, return the bare number without units or thousands separators.
- For a category, return only the label itself (for example "C", not "port C (Cherbourg)").
- For a list, return one item per element, in the report's order, labels only.
- If the report says it could not answer, or gives no answer, return null / an empty list."""

EXTRACT_USER = """\
Question: {question}

Report:
{report}"""
