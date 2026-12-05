# Self-Correcting Data-Analysis Agent

Upload a CSV, ask a question in plain English, and get a short report: the answer, the
numbers behind it, charts, and the exact code that produced every result.

**The core rule: the LLM never guesses numbers.** Every number in the report must come
from code that actually ran on the data, and a deterministic check enforces it.

Built with LangGraph, pandas, a Jupyter-kernel sandbox, Streamlit and MLflow. The full
design is in [docs/SPEC.md](docs/SPEC.md).

<!-- Demo GIF placeholder: record the Streamlit page answering a question, save it as
     docs/demo.gif, then uncomment the next line.
![Demo](docs/demo.gif)
-->
> _Demo GIF to be added (`docs/demo.gif`)._

## How it works

```mermaid
flowchart TD
    Q[Question + CSV] --> P[Profiler<br/>columns, types, ranges, samples]
    P --> PL[Planner<br/>3-6 checkable steps]
    PL --> C[Coder<br/>pandas code for one step]
    C --> S[Sandbox<br/>safety check, then run in a Jupyter kernel]
    S --> CR{Critic<br/>rules first, then LLM}
    CR -- retry, up to 3 attempts --> C
    CR -- pass, or give up --> A[Advance<br/>next step / mark step failed]
    A -- more steps --> C
    A -- all steps done --> R[Reporter<br/>answer + grounding check]
    R --> OUT[Report: answer, numbers, charts, code]
```

| Node | Uses an LLM? | What it does |
|---|---|---|
| Profiler | No | Row/column counts, types, nulls, ranges, low-cardinality values, date ranges, 5 sample rows |
| Planner | Yes | Turns the question into 3–6 concrete steps using only real column names |
| Coder | Yes | Writes pandas code for the current step; on a retry it is shown the previous code and the specific problem |
| Sandbox | No | Rejects unsafe code with an AST check, then runs it in a persistent kernel with a 30 s timeout |
| Critic | Rules, then LLM | Layer 1: errors, empty output, empty/NaN results, unknown columns, impossible values. Layer 2: "does this output achieve the step goal?" |
| Advance | No | Moves to the next step, or marks the step failed after 3 attempts |
| Reporter | Yes | Writes the answer and supporting numbers; charts and code sections are added in plain Python |

Two things keep the report honest:

- **The critic loop.** A step whose code crashes or whose output looks wrong is sent back to
  the Coder with the reason, up to three attempts. Every attempt is kept in `history`.
- **The grounding check.** After the report is written, every number in it is extracted
  and matched against the printed output of the steps that passed. Unmatched numbers
  trigger one rewrite; any that remain are listed in a warning at the top of the report.

## Setup

Requires Python 3.11+ and a [Groq](https://console.groq.com) API key.

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # Windows
# .venv/bin/python -m pip install -r requirements.txt     # macOS / Linux
```

Copy `.env.example` to `.env` and fill it in:

| Variable | Required | Meaning |
|---|---|---|
| `GROQ_API_KEY` | Yes | Your Groq key. Never commit `.env`. |
| `GROQ_MODEL` | Yes | Model name. There is no default in the code. |
| `LANGSMITH_API_KEY`, `LANGSMITH_TRACING` | No | Turn on LangSmith tracing (not tested in this project). |

The model must support Groq's strict structured outputs. The project was developed with
`openai/gpt-oss-120b` and evaluated with `openai/gpt-oss-20b`.

## Usage

Run the commands below from the project root with the virtual environment active.

```bash
# One question from the command line
python -m agent.run --csv datasets/titanic.csv --question "What fraction of female passengers survived?"

# The web page
streamlit run app/streamlit_app.py

# Tests (no network; the tests that call the real model are skipped by default)
pytest
pytest -m llm          # live smoke test, uses tokens

# Evaluation
python -m eval.reference_answers                 # recompute expected answers
python -m eval.run_eval --config full            # one config
python -m eval.run_eval --config all --resume    # all four, continuing after a rate limit
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Each run writes its report and charts to `runs/<run id>/`.

### Using the page

- **Your data**: upload a CSV in the sidebar, or pick one of the sample datasets below
  the upload box. "Preview" shows the first rows and the column names.
- **Ask**: type a question in the box at the bottom and press Enter, or click one of the
  example questions shown before the first question.
- **Review the plan**: the agent shows the steps it intends to take. Edit, remove or add
  steps, then click "Approve and run". Switch this off in the sidebar to skip it.
- **Read the answer**: every question and its answer stay on the page, newest open,
  older ones collapsed. Each has two tabs: *Answer* (with any charts) and *How it was
  worked out*, which shows each step's code, output and critic verdict.
- **Follow up**: later questions can build on earlier answers ("plot that", "and for
  2013?"). "Start a new session" clears the page and the remembered results.

### Docker

```bash
docker build -t data-analysis-agent .
docker run --rm -p 8501:8501 --env-file .env data-analysis-agent
```

Then open http://localhost:8501. The image packages the app; it does not isolate the
generated code (see [Limitations](#limitations)).

Two things to know:

- Write the values in `.env` without quotes (`GROQ_API_KEY=gsk_...`). Docker's
  `--env-file` passes quotes through as part of the value, and Groq then rejects the key.
- The first build downloads about 1.6 GB. On a slow connection it may fail with a
  timeout; run the same command again and it continues from where it stopped.

## Evaluation

Every auto-scored question in `eval/questions.jsonl` has a small pandas function in
`eval/reference_answers.py` that computes its expected answer, so the ground truth is
reviewable code and is never written by hand or by an LLM. To add a question: append a
line with `"expected": null`, add a function decorated with `@reference("<id>")`, and run
`python -m eval.reference_answers`. Use `"ordered": true` on list questions that ask for
a ranking. `open` ("why") questions need no function; their answers go to a CSV for
manual scoring.

Scoring uses one structured LLM call to pull the final answer out of the report, then
plain Python: relative error for numbers, case-insensitive match for categories, set or
ordered equality for lists.

Four configurations show what each component contributes:

| Config | What changes |
|---|---|
| `full` | Everything on |
| `no_critic` | Critic always passes, so every step gets one try |
| `no_profiler` | The profile contains column names only |
| `det_critic_only` | Rule-based critic only, no LLM critic |

### Results

> **Read this first.** These numbers come from a real `run_eval` run, but on only
> **3 questions**. Every configuration answered all three correctly, so this table shows
> that the harness works. It does **not** show how much the critic or the profiler
> helps. The target is 30–50 questions across four difficulty levels; the table will be
> replaced when that set exists.

Model: `openai/gpt-oss-20b`. Source: [eval/results/summary.md](eval/results/summary.md).

| Metric | full | no_critic | no_profiler | det_critic_only |
|---|---:|---:|---:|---:|
| Accuracy (3 questions) | 100.0% | 100.0% | 100.0% | 100.0% |
| First-try step success rate | 100.0% | 100.0% | 91.7% | 100.0% |
| Average attempts per step | 1.00 | 1.00 | 1.08 | 1.00 |
| Average steps per question | 3.67 | 3.67 | 4.00 | 3.67 |
| Average tokens per question | 13,286 | 9,799 | 11,556 | 9,809 |
| Average latency per question (s) | 82.36 | 67.05 | 80.39 | 56.61 |
| Critic catches, rules `[det]` | 0 | 0 | 0 | 0 |
| Critic catches, LLM `[llm]` | 0 | 0 | 1 | 0 |

What can be said from this run:

- The LLM critic costs about 3,500 extra tokens per question (`full` vs
  `det_critic_only`) and had nothing to catch on these questions.
- The only rejected attempt was in `no_profiler`, where the LLM critic sent one step back
  and the retry passed.
- The run predates two later changes (plain-function nodes, strict structured output).
  The numbers have not been regenerated since.

Results for the full question set: _pending._

### Failure analysis

The evaluation above produced no wrong answers, so there are no evaluated failures to
analyse yet. This section will be filled in from the full run. Failure categories the
harness already counts: wrong column, wrong logic, crashed code, ungrounded report,
timeout, and agent error.

What follows are failures actually observed while building the system, with what
happened to each. They are examples, not measured rates.

| Observed failure | Where | Outcome |
|---|---|---|
| Coder wrote `import os` to create the charts folder | Live UI run, Superstore | Blocked by the safety check; the retry removed it and the step passed. The prompt now says the folder exists. |
| `sort_values()` called without `by`, then a `NameError` in the next step | Before the critic existed | Both steps "passed" and the report did not mention them. With the critic on, errors like this are retried. |
| Model asked for the answer "C" tried to call a tool named `csharp` | Answer extraction during evaluation | A correct answer was scored wrong. Fixed by switching from tool calling to JSON-schema output. |
| Model returned the JSON schema itself instead of filling it in | Coder, `gpt-oss-120b` | The run failed after 3 attempts. Fixed by turning on Groq's `strict` mode. |
| Report wrote "Prairie" where the data says "Prarie" | Live UI run, Superstore | Not caught. The grounding check covers numbers, not text. |

## Limitations

- **The sandbox is a guardrail, not a security boundary.** Generated code runs in a
  Jupyter kernel on the same machine, as the same user, with the same file and network
  access as the app. The AST safety check is a denylist that stops an LLM's honest
  mistakes (importing `os`, calling `open`, writing files); a determined attacker could
  get around it. The Dockerfile does not change this: the kernel runs inside the same
  container as the app. Do not run this on CSVs or questions from people you do not
  trust. Real isolation (a separate container with no network, a read-only filesystem
  and a memory limit) is planned for v2.
- **The evaluation is too small to support conclusions.** Three questions, one model.
- **Grounding only checks numbers.** A report can still misstate a name or draw a wrong
  conclusion from correct numbers. The check is also deliberately lenient: it ignores
  sign, accepts a percentage for a printed fraction, and accepts rounding to a whole
  number, so a small integer can match by coincidence.
- **The rule-based critic is best-effort.** Its "percentage over 100" and "negative value"
  checks are skipped for steps whose goal mentions a change or difference, using a
  keyword list. A result of `inf` is not caught.
- **A failed step is replanned only once.** If the revised step also fails, it is marked
  failed and the run continues; later steps that needed its result will usually fail too.
  A replan roughly doubles the token cost of a question.
- **Easy questions are over-planned.** The 3-step minimum turns a one-line calculation
  into three or four LLM round trips, so simple questions take about a minute.
- **One CSV at a time.** No multiple files or databases. Follow-up questions only see
  the last three questions of the session, and only the page supports them (the command
  line and the evaluation answer one question per run).
- **An open session keeps a kernel process running.** Closing the browser tab without
  clicking "Start a new session" leaves it running until the app stops.
- **Tied to Groq.** The LLM setup uses `langchain-groq` and Groq's strict structured
  output. On the free tier, the daily token limit allows roughly 15–20 questions per
  model per day, and the per-minute limit (about 8,000 tokens) is smaller than one
  question, so the app pauses for up to a minute at a time while Groq's limit resets.
- **Tested in two environments only:** Windows with Python 3.13, and the Docker image
  (Linux, Python 3.12).

## Datasets

| File | Rows | Source | Licence |
|---|---|---|---|
| `datasets/titanic.csv` | 891 | https://github.com/datasciencedojo/datasets/blob/master/titanic.csv | No explicit licence in the mirror; the Kaggle "Titanic" training set, widely redistributed for teaching. |
| `datasets/seattle_weather.csv` | 1,461 | https://github.com/vega/vega-datasets/blob/main/data/seattle-weather.csv | vega-datasets is BSD-3-Clause; underlying data from NOAA (US government, public domain). |
| `datasets/superstore.csv` | 8,399 | https://github.com/curran/data/tree/gh-pages/superstoreSales | Tableau "Superstore Sales" sample data. No open licence stated; included for evaluation only. Replace it if you need clean licensing. |

`superstore.csv` was re-encoded from ISO-8859-1 with CR line endings to UTF-8 with LF
so that a plain `pd.read_csv(path)` works. No values were changed.

## Project layout

```
agent/
  state.py          AgentState and StepRecord
  models.py         Pydantic models for structured LLM output
  prompts.py        every prompt template
  llm.py            get_llm() and the structured-output helper
  grounding.py      the number-grounding check
  graph.py          graph wiring and routing
  run.py            run_agent() and the command-line entry point
  nodes/            profiler, planner, coder, sandbox_node, critic, reporter
sandbox/
  safety.py         AST safety check
  kernel.py         persistent Jupyter kernel executor
eval/
  questions.jsonl   the question set
  reference_answers.py   ground truth as pandas code
  scoring.py        answer extraction and scoring
  run_eval.py       ablation configs, metrics, MLflow, summary
  results/          <config>.json and summary.md
app/streamlit_app.py     the web page
datasets/           the CSVs used for evaluation
tests/              160 tests that need no network, plus one live smoke test
docs/SPEC.md        the design
```

## Status

v1 milestones M1–M7 are built. Still open:

- Write the remaining evaluation questions and rerun all four configs.
- Record the demo GIF.
- The Docker image has been built and checked once: the 160 tests pass inside the
  container, and a live question was answered correctly both from the command line and
  through the page served by the container.
- v2, in progress:
  - Done: **human plan approval.** With "Review the plan before it runs" switched on in
    the sidebar (the default), the run pauses after planning and shows the plan as an
    editable form; it continues when you approve. The switch can be changed between
    questions. Trimming the plan is also the simplest way to
    spend fewer tokens on an easy question.
  - Done: **replanning.** When a step fails (three attempts used up, or the critic says
    it cannot be done), the planner keeps the steps that passed and rewrites the rest,
    using the failure as input. This happens at most once per run; if the revised step
    fails as well, it is marked failed and the run continues. With plan review on, the
    revised plan is shown for approval too.
  - Done: **follow-up questions.** Every question after the first in a session is a
    follow-up. It runs in the same kernel, so variables from earlier questions are still
    there, and the planner and coder are shown the earlier questions, answers and
    variable names. Each follow-up keeps its own folder for its report and charts.
    The kernel stays open until you click "Start a new session" or switch to other data.
  - Not started: multiple CSVs, a Docker-based sandbox.
