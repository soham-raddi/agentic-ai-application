# SPEC: Self-Correcting Data-Analysis Agent

## 1. Goal

Given a CSV and a natural-language question (e.g. "Which region's revenue dropped the most last quarter, and why?"), return a short report containing:

- the answer in plain language
- the numbers behind it, each traceable to a specific step's output
- one or two charts where useful
- the exact code that produced every result

The project must also include an evaluation harness that measures accuracy and shows how much each component (especially the critic loop) contributes.

## 2. Architecture

```
User question + CSV
        ↓
   [Profiler]  → columns, dtypes, nulls, ranges, sample rows (deterministic)
        ↓
   [Planner]   → 3–6 concrete, checkable analysis steps
        ↓
   [Coder]     → pandas code for the current step
        ↓
   [Sandbox]   → executes code, captures stdout / errors / charts
        ↓
   [Critic]    → deterministic checks, then LLM check
     ↙   ↓    ↘
 retry  next  replan/fail
 (Coder, (Coder,   (v1: Reporter, step marked failed;
  max 3)  step+1)   v2: Planner)
        ↓ all steps done
   [Reporter]  → grounded final report
```

## 3. Repository layout

```
agent/
  state.py          # AgentState, StepRecord
  models.py         # Pydantic models for structured LLM output
  prompts.py        # all prompt templates
  llm.py            # get_llm(): ChatGroq from env vars
  graph.py          # build_graph(): StateGraph wiring + routing
  nodes/
    profiler.py
    planner.py
    coder.py
    sandbox_node.py # thin wrapper calling sandbox/
    critic.py
    reporter.py
sandbox/
  kernel.py         # persistent Jupyter kernel executor
  safety.py         # AST safety check
eval/
  questions.jsonl
  reference_answers.py
  run_eval.py
  scoring.py
  results/
app/
  streamlit_app.py
datasets/           # small public CSVs used for eval
tests/
docs/SPEC.md
Dockerfile
requirements.txt
README.md
```

## 4. State

```python
from typing import TypedDict, Annotated
import operator

class StepRecord(TypedDict):
    step_id: int
    goal: str
    code: str
    stdout: str
    error: str | None
    charts: list[str]
    critic_verdict: str      # "pass" | "retry" | "replan"
    critic_feedback: str
    attempt: int             # 1-based attempt number for this step

class AgentState(TypedDict):
    question: str
    dataset_path: str
    profile: dict
    plan: list[str]
    current_step: int        # 0-based index into plan
    history: Annotated[list[StepRecord], operator.add]   # append-only, includes failed attempts
    retry_count: int         # attempts used on current step
    failed_steps: list[int]
    final_report: str | None
    config: dict             # ablation flags, see §8
```

`history` is append-only: every attempt (including failures) is recorded. The Reporter and the evaluation both read it.

## 5. Nodes

### 5.1 Profiler (no LLM by default)

Load the CSV with pandas and produce:

- row and column count
- per column: name, dtype, null count, unique count
- numeric columns: min, max, mean
- low-cardinality columns (≤ 20 unique): the list of values
- datetime-like columns: attempt parsing; report min/max date
- 5 sample rows

Return it as a JSON-serialisable dict. Optional (behind config flag `profile_semantic_hints`): one LLM call adding a one-line guess per column of what it represents.

Tests: profile output on a small fixture CSV matches expected values exactly.

### 5.2 Planner

Inputs: question, profile. Output: Pydantic `Plan(steps: list[str])`, 3–6 steps.

Prompt requirements:

- Use only column names that appear in the profile.
- Each step must produce a concrete, checkable result (a table, a number, a ranked list). No vague steps like "analyse trends".
- The final step should directly answer the question.

### 5.3 Coder

Inputs: current step goal, profile, a summary of previous passed steps (goal, truncated stdout ≤ 1500 chars, names of variables they created).

On retry, also: the previous attempt's code, the error or critic feedback, and the instruction "fix this specific problem; do not rewrite unrelated parts".

Output: Pydantic `CodeOutput(code: str, result_variable: str)`.

Rules given to the model:

- The dataframe is already loaded as `df`. Do not reload the file.
- `print()` the result in a readable form (use `.to_string()` for small frames, `.head(20)` for large ones).
- Assign reusable results to a clearly named variable.
- Save charts with `plt.savefig(f"charts/step_{step_id}.png", bbox_inches="tight")` then `plt.close()`. Never call `plt.show()`.
- No file writes other than charts, no network, no imports beyond pandas, numpy, matplotlib.

### 5.4 Sandbox

Implementation: one persistent IPython kernel per run via `jupyter_client` (`KernelManager`), so variables persist between steps like a notebook.

- On start: `import pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; df = pd.read_csv(path)`.
- Before executing any code, run `safety.check(code)`. If it fails, return the safety error as `error` without executing.
- Execute with a timeout (default 30 s). On timeout, interrupt the kernel and return a timeout error.
- Capture stdout, the error traceback (shortened to the last ~15 lines), and any new files in the run's `charts/` directory.
- Shut the kernel down at the end of the run.

`safety.check` (AST-based) rejects:

- imports of `os`, `sys`, `subprocess`, `socket`, `shutil`, `requests`, `urllib`, `http`, `pathlib`, `pickle`, `importlib`
- calls to `eval`, `exec`, `compile`, `__import__`, `open`, `input`
- attribute access to dunder attributes (`__class__`, `__globals__`, etc.)
- `df.to_csv` / `to_excel` / `to_parquet` / `to_pickle` calls

Tests: safety check accepts normal pandas code and rejects each banned pattern; kernel executor returns correct stdout, captures a deliberate exception, and times out an infinite loop.

### 5.5 Critic

Two layers. Layer 1 always runs. Layer 2 runs only if layer 1 passes and config `llm_critic` is true.

Layer 1, deterministic (no LLM):

- execution error or timeout → `retry`
- empty stdout → `retry`
- result variable is an empty DataFrame/Series, or all-NaN → `retry`
- code references a column name not in the profile (string literals in `df["..."]` / `df.col`) → `retry`, feedback lists the valid columns
- any printed percentage > 100 or a negative value in a column whose profile min ≥ 0 → `retry` (best-effort, keep it simple)

Layer 2, LLM: given step goal, code and stdout, return Pydantic `CriticVerdict(verdict: Literal["pass","retry","replan"], reason: str, fix_hint: str)`. The question asked: does this output actually achieve the step goal?

Record which layer produced the verdict in `critic_feedback` (prefix `[det]` or `[llm]`) so the evaluation can count catches per layer.

### 5.6 Routing after Critic

```
if verdict == "pass":
    if current_step is last → "reporter"
    else → advance step, reset retry_count → "coder"
elif verdict == "retry" and retry_count < 3 → "coder"
else (replan, or retries exhausted):
    v1: add step to failed_steps, advance → "coder" or "reporter"
    v2: → "planner" with the failure reason
```

Implement advancing in a small `advance` node rather than mutating state inside the router function.

### 5.7 Reporter

Inputs: question, plan, all passed `StepRecord`s, failed steps.

Output: markdown report with a direct answer first, then supporting numbers, each tagged with its source step (e.g. "(step 3)"), then charts, then a collapsible code section per step. If any step failed, say so plainly.

Grounding check (deterministic, after generation): extract every number from the report with a regex, normalise (strip commas, %, currency), and confirm each appears in some passed step's stdout (allow rounding to 1–2 decimals). If any number is ungrounded, regenerate once with the list of offending numbers; if still ungrounded, append a warning listing them. Tests cover this check without an LLM.

## 6. Graph

Built in `agent/graph.py` with `StateGraph(AgentState)`:

`profiler → planner → coder → sandbox → critic → (router) → coder | advance | reporter | planner`, `reporter → END`.

Compile with a `MemorySaver` checkpointer from the start (needed for v2's human approval; harmless in v1).

## 7. UI (Streamlit)

Single page: CSV upload, question box, Run button. While running, show each node's progress (stream graph events). Then show the report, charts, and an expander per step with code, stdout, critic verdict and attempt count. No extra pages.

## 8. Evaluation

### 8.1 Data

3–4 small public datasets in `datasets/` (e.g. Titanic, a retail/superstore sales dataset, a daily weather dataset). Record the source URL and licence for each in the README.

`eval/questions.jsonl`, one object per line:

```json
{"id": "titanic_04", "dataset": "titanic.csv", "question": "...",
 "answer_type": "number", "difficulty": "aggregation",
 "expected": 0.742, "tolerance": 0.01}
```

`answer_type`: `number` | `category` | `list` | `open` (open = manually scored "why" questions).
`difficulty`: `lookup` | `aggregation` | `comparison` | `multi_step`.
Target 30–50 questions, spread across all four difficulty levels.

`eval/reference_answers.py` computes every `expected` value with plain pandas and writes it into the JSONL. Each question has a small function there, so the ground truth itself is reviewable code.

### 8.2 Scoring

To avoid fragile parsing of the prose report, add one final structured LLM call during evaluation: given the report, extract the final answer into the expected `answer_type`. Then:

- `number`: relative error ≤ tolerance
- `category`: case-insensitive exact match
- `list`: set equality (or ordered equality if the question asks for a ranking)
- `open`: written to a CSV for manual scoring, excluded from the auto accuracy

### 8.3 Ablation configs

`run_eval.py --config <name>`:

| Config | Flags |
|---|---|
| `full` | everything on |
| `no_critic` | critic always passes (first-try only) |
| `no_profiler` | profile contains only column names, no types/stats |
| `det_critic_only` | layer 1 only, `llm_critic=false` |

### 8.4 Metrics (logged to MLflow, one run per config)

- accuracy overall and per difficulty level
- first-try success rate (from `history`: steps passing on attempt 1)
- average attempts per step, average steps per question
- tokens and wall-clock latency per question
- failure categories: wrong column, wrong logic, crashed code, ungrounded report, timeout
- critic catches by layer (`[det]` vs `[llm]`)

Also write `eval/results/<config>.json` and a combined markdown table to `eval/results/summary.md`.

## 9. Milestones

Stop after each one and report back.

**M1: Data, profiler, eval skeleton.** Datasets in place, profiler + tests, `questions.jsonl` format, `reference_answers.py` scaffold with 3 example questions. I write the remaining questions myself.
*Accept:* `pytest` passes; reference script regenerates expected values.

**M2: Sandbox.** Kernel executor, safety check, chart capture, timeout.
*Accept:* tests for allowed code, each banned pattern, exception capture, timeout and chart capture all pass, with no LLM involved.

**M3: Linear graph.** Planner, Coder, Sandbox node, a pass-through Critic, simple Reporter. End-to-end run from a CLI script (`python -m agent.run --csv ... --question ...`).
*Accept:* 3 easy eval questions answered end-to-end.

**M4: Critic loop.** Both critic layers, routing, retry limit, advance node, failed-step handling.
*Accept:* a test with a mocked Coder that fails twice then succeeds shows 3 attempts in history and a pass; a mocked Coder that always fails stops after 3 attempts.

**M5: Reporter grounding + UI.** Step-tagged report, grounding check + tests, Streamlit app.
*Accept:* grounding tests pass; UI runs a question end-to-end.

**M6: Evaluation.** Scoring, all four ablation configs, MLflow logging, summary table.
*Accept:* `summary.md` generated from real runs.

**M7: Packaging.** Dockerfile, README (architecture diagram, setup, results table from M6, failure analysis, limitations including the sandbox caveat), demo GIF placeholder.

### v2 (after v1 is complete; do not start without asking)

- Human plan approval: `interrupt_before=["coder"]`, editable plan in Streamlit.
- Replanning: critic `replan` / exhausted retries route to Planner with the failure reason.
- Follow-up questions: keep kernel and state across questions in one session.
- Multiple CSV files.
- Docker-based sandbox (`--network none`, read-only FS, memory limit).

### Stretch

- SQL databases as a data source.
- Compare two LLMs on the evaluation set.
- Run a subset of a public data-analysis agent benchmark (check which are current).
