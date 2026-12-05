"""Evaluation harness (SPEC §8).

    python -m eval.run_eval --config full
    python -m eval.run_eval --config all            # the four ablation configs in turn
    python -m eval.run_eval --config full --limit 5 # first 5 questions only
    python -m eval.run_eval --config all --resume   # continue after a rate limit or crash
    python -m eval.run_eval --summary-only          # rebuild summary.md from saved results

Writes eval/results/<config>.json, eval/results/<config>_open.csv (answers to
`open` questions, for manual scoring), eval/results/summary.md, and logs one
MLflow run per config.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from agent.nodes.reporter import report_body
from agent.run import run_agent
from eval import scoring
from eval.reference_answers import DATASETS_DIR, QUESTIONS_PATH, load_questions

RESULTS_DIR = Path(__file__).resolve().parent / "results"
MLFLOW_EXPERIMENT = "data-analysis-agent"

# SPEC §8.3. Flags not listed keep their defaults (everything on).
CONFIGS: dict[str, dict] = {
    "full": {},
    "no_critic": {"critic": False},
    "no_profiler": {"profiler": False},
    "det_critic_only": {"llm_critic": False},
}
CONFIG_DESCRIPTIONS = {
    "full": "everything on",
    "no_critic": "critic always passes (first try only)",
    "no_profiler": "profile has column names only",
    "det_critic_only": "deterministic critic only",
}

DIFFICULTIES = ["lookup", "aggregation", "comparison", "multi_step"]
FAILURE_CATEGORIES = ["wrong_column", "wrong_logic", "crashed_code", "ungrounded_report", "timeout", "agent_error"]
FAILURE_DEFINITIONS = {
    "wrong_column": "a step used a column that does not exist (critic catch or KeyError)",
    "wrong_logic": "the answer was wrong although no step failed, or the LLM critic rejected a step",
    "crashed_code": "a step raised an error other than a timeout",
    "ungrounded_report": "the final report kept numbers that no step output supports",
    "timeout": "a step hit the execution timeout",
    "agent_error": "the run itself raised an exception and produced no report",
}


class EvalAborted(RuntimeError):
    """The provider refused further calls (rate limit / quota). Not a wrong answer."""


def _is_rate_limit(exc: BaseException) -> bool:
    return type(exc).__name__ == "RateLimitError" or getattr(exc, "status_code", None) == 429


# -- per-question analysis -------------------------------------------------------

def failure_categories(history: list[dict], failed_steps: list[int], ungrounded: list[str],
                       correct: bool | None) -> list[str]:
    """Problems seen anywhere in a run. A question can be in several categories,
    including ones the critic loop recovered from."""
    found: set[str] = set()
    for record in history:
        error = record.get("error") or ""
        feedback = record.get("critic_feedback") or ""
        if error.startswith("TimeoutError"):
            found.add("timeout")
        elif error:
            found.add("crashed_code")
        if "do not exist in df" in feedback or "KeyError" in error:
            found.add("wrong_column")
        if record["critic_verdict"] != "pass" and feedback.startswith("[llm]"):
            found.add("wrong_logic")
    if ungrounded:
        found.add("ungrounded_report")
    if correct is False and not failed_steps:
        found.add("wrong_logic")
    return [c for c in FAILURE_CATEGORIES if c in found]


def step_stats(history: list[dict]) -> dict:
    """Counts derived from the append-only history."""
    steps: dict[int, list[dict]] = {}
    for record in history:
        steps.setdefault(record["step_id"], []).append(record)
    rejected = [r for r in history if r["critic_verdict"] != "pass"]
    return {
        "steps": len(steps),
        "attempts": len(history),
        "first_try_passes": sum(1 for a in steps.values() if a[0]["critic_verdict"] == "pass"),
        "det_catches": sum(1 for r in rejected if r["critic_feedback"].startswith("[det]")),
        "llm_catches": sum(1 for r in rejected if r["critic_feedback"].startswith("[llm]")),
    }


def evaluate_question(question: dict, config: dict, llm, runs_dir: Path, datasets_dir: Path) -> dict:
    """Run the agent on one question, extract its answer and score it."""
    from langchain_core.callbacks import UsageMetadataCallbackHandler

    usage = UsageMetadataCallbackHandler()
    row = {
        "id": question["id"], "dataset": question["dataset"], "question": question["question"],
        "answer_type": question["answer_type"], "difficulty": question["difficulty"],
        "expected": question.get("expected"), "answer": None, "correct": None, "error": None,
    }
    started = time.monotonic()
    try:
        final = run_agent(
            str(Path(datasets_dir) / question["dataset"]), question["question"],
            config=config, runs_dir=str(runs_dir), callbacks=[usage],
        )
    except Exception as exc:  # one broken question must not stop the evaluation
        if _is_rate_limit(exc):
            raise EvalAborted(str(exc)) from exc
        row.update(
            latency_s=round(time.monotonic() - started, 2), tokens=_total_tokens(usage),
            error=f"{type(exc).__name__}: {exc}", correct=None if question["answer_type"] == "open" else False,
            steps=0, attempts=0, first_try_passes=0, det_catches=0, llm_catches=0,
            failed_steps=[], replans=0, ungrounded_numbers=[], failure_categories=["agent_error"],
            run_dir=None,
        )
        return row
    # latency and tokens cover the agent only, not the scoring call below
    row["latency_s"] = round(time.monotonic() - started, 2)
    row["tokens"] = _total_tokens(usage)

    body = report_body(final["final_report"] or "")
    if question["answer_type"] == "open":
        row["answer"] = body
    else:
        try:
            row["answer"] = scoring.extract_answer(llm, question["question"], question["answer_type"], body)
        except RuntimeError as exc:
            row["error"] = f"answer extraction failed: {exc}"
        except Exception as exc:
            if _is_rate_limit(exc):
                raise EvalAborted(str(exc)) from exc
            raise
        row["correct"] = bool(scoring.score(question, row["answer"]))

    history = final["history"]
    row.update(step_stats(history))
    row.update(
        failed_steps=final.get("failed_steps", []),
        replans=final.get("replan_count", 0),
        ungrounded_numbers=final.get("ungrounded_numbers", []),
        failure_categories=failure_categories(
            history, final.get("failed_steps", []), final.get("ungrounded_numbers", []), row["correct"]
        ),
        run_dir=final["run_dir"],
    )
    return row


def _total_tokens(usage) -> int:
    return sum(int(model.get("total_tokens", 0)) for model in usage.usage_metadata.values())


# -- aggregation -----------------------------------------------------------------

def _ratio(numerator: float, denominator: float) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def aggregate(rows: list[dict]) -> dict:
    scored = [r for r in rows if r["correct"] is not None]
    steps = sum(r["steps"] for r in rows)
    metrics = {
        "questions": len(rows),
        "scored_questions": len(scored),
        "open_questions": len(rows) - len(scored),
        "correct": sum(1 for r in scored if r["correct"]),
        "accuracy": _ratio(sum(1 for r in scored if r["correct"]), len(scored)),
        "first_try_success_rate": _ratio(sum(r["first_try_passes"] for r in rows), steps),
        "avg_attempts_per_step": _ratio(sum(r["attempts"] for r in rows), steps),
        "avg_steps_per_question": _ratio(steps, len(rows)),
        "avg_tokens_per_question": _ratio(sum(r["tokens"] for r in rows), len(rows)),
        "avg_latency_s_per_question": _ratio(sum(r["latency_s"] for r in rows), len(rows)),
        "critic_catches_det": sum(r["det_catches"] for r in rows),
        "critic_catches_llm": sum(r["llm_catches"] for r in rows),
        "questions_with_failed_steps": sum(1 for r in rows if r["failed_steps"]),
        "questions_replanned": sum(1 for r in rows if r.get("replans")),
    }
    for difficulty in DIFFICULTIES:
        subset = [r for r in scored if r["difficulty"] == difficulty]
        metrics[f"accuracy_{difficulty}"] = _ratio(sum(1 for r in subset if r["correct"]), len(subset))
        metrics[f"n_{difficulty}"] = len(subset)
    for category in FAILURE_CATEGORIES:
        metrics[f"failure_{category}"] = sum(1 for r in rows if category in r["failure_categories"])
    return metrics


# -- output ------------------------------------------------------------------------

def write_results(name: str, config: dict, model: str, rows: list[dict], results_dir: Path) -> dict:
    results_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "config": name, "flags": config, "model": model,
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "metrics": aggregate(rows), "questions": rows,
    }
    (results_dir / f"{name}.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    open_rows = [r for r in rows if r["answer_type"] == "open"]
    if open_rows:
        with open(results_dir / f"{name}_open.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "question", "report_answer", "manual_score", "notes"])
            for r in open_rows:
                writer.writerow([r["id"], r["question"], r["answer"] or r["error"] or "", "", ""])
    return result


def _cell(value, kind: str = "") -> str:
    if value is None:
        return "n/a"
    if kind == "pct":
        return f"{value * 100:.1f}%"
    if kind == "int":
        return f"{value:,.0f}"
    if kind == "float":
        return f"{value:.2f}"
    return str(value)


def write_summary(results_dir: Path = RESULTS_DIR) -> Path:
    """Combined markdown table from every saved <config>.json."""
    results = {}
    for name in CONFIGS:
        path = results_dir / f"{name}.json"
        if path.is_file():
            results[name] = json.loads(path.read_text(encoding="utf-8"))
    lines = ["# Evaluation summary", ""]
    if not results:
        lines.append("No results yet. Run `python -m eval.run_eval --config all`.")
    else:
        names = list(results)
        metrics = {n: results[n]["metrics"] for n in names}
        counts = {metrics[n]["questions"] for n in names}
        lines.append(
            "Model(s): " + ", ".join(sorted({results[n]["model"] for n in names}))
            + ". Questions per config: " + ", ".join(f"{n} {metrics[n]['questions']}" for n in names) + "."
        )
        if len(counts) > 1:
            lines.append("")
            lines.append("**Configs were run on different numbers of questions, so columns are not directly comparable.**")
        smallest = min(metrics[n]["scored_questions"] for n in names)
        if smallest < 20:
            lines.append("")
            lines.append(
                f"**Only {smallest} auto-scored questions.** Differences between configs at this "
                "sample size are not meaningful; treat this table as a check that the harness works."
            )

        def table(title: str, rows: list[tuple[str, str, str]]) -> None:
            lines.extend(["", f"## {title}", "", "| Metric | " + " | ".join(names) + " |",
                          "|---|" + "---:|" * len(names)])
            for label, key, kind in rows:
                lines.append(f"| {label} | " + " | ".join(_cell(metrics[n].get(key), kind) for n in names) + " |")

        table("Accuracy", [("Overall", "accuracy", "pct")] + [
            (f"{d.replace('_', ' ').capitalize()} (n={'/'.join(str(metrics[n][f'n_{d}']) for n in names)})",
             f"accuracy_{d}", "pct") for d in DIFFICULTIES
        ])
        table("Process", [
            ("First-try step success rate", "first_try_success_rate", "pct"),
            ("Average attempts per step", "avg_attempts_per_step", "float"),
            ("Average steps per question", "avg_steps_per_question", "float"),
            ("Average tokens per question", "avg_tokens_per_question", "int"),
            ("Average latency per question (s)", "avg_latency_s_per_question", "float"),
            ("Questions with a failed step", "questions_with_failed_steps", ""),
            ("Questions where the plan was revised", "questions_replanned", ""),
        ])
        table("Critic catches by layer (attempts rejected)", [
            ("Deterministic `[det]`", "critic_catches_det", ""),
            ("LLM `[llm]`", "critic_catches_llm", ""),
        ])
        table("Failure categories (questions affected)", [
            (c.replace("_", " ").capitalize(), f"failure_{c}", "") for c in FAILURE_CATEGORIES
        ])
        lines.extend(["", "A question can appear in several failure categories, and is counted even "
                      "when the critic loop recovered from the problem.", ""])
        lines.extend(f"- **{c.replace('_', ' ').capitalize()}**: {FAILURE_DEFINITIONS[c]}" for c in FAILURE_CATEGORIES)
        lines.extend(["", "## Configs", ""])
        lines.extend(f"- `{n}`: {CONFIG_DESCRIPTIONS[n]}" for n in names)
    path = results_dir / "summary.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def log_to_mlflow(result: dict, results_dir: Path) -> str | None:
    """One MLflow run per config. Returns a note if logging was skipped."""
    try:
        import mlflow
    except ImportError:
        return "mlflow is not installed; skipped MLflow logging"
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        mlflow.set_tracking_uri(f"sqlite:///{(results_dir.parent.parent / 'mlflow.db').as_posix()}")
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    with mlflow.start_run(run_name=result["config"]):
        mlflow.log_params({"config": result["config"], "model": result["model"],
                           **{f"flag_{k}": v for k, v in result["flags"].items()}})
        mlflow.log_metrics({k: float(v) for k, v in result["metrics"].items() if v is not None})
        mlflow.log_artifact(str(results_dir / f"{result['config']}.json"))
    return None


# -- driver ------------------------------------------------------------------------

def _partial_path(results_dir: Path, name: str) -> Path:
    return results_dir / f"{name}.partial.jsonl"


def run_config(name: str, questions: list[dict], llm, model: str, results_dir: Path = RESULTS_DIR,
               datasets_dir: Path = DATASETS_DIR, use_mlflow: bool = True, resume: bool = False,
               log=print) -> dict:
    """Run one config over `questions`.

    Each finished question is appended to <config>.partial.jsonl, so a run cut
    short by a rate limit can continue with resume=True. Raises EvalAborted
    (leaving the partial file in place) if the provider refuses further calls;
    the final <config>.json is only written once every question has run.
    """
    config = dict(CONFIGS[name])
    results_dir.mkdir(parents=True, exist_ok=True)
    partial = _partial_path(results_dir, name)
    done: dict[str, dict] = {}
    if resume and partial.is_file():
        for line in partial.read_text(encoding="utf-8").splitlines():
            if line.strip():
                saved = json.loads(line)
                done[saved["id"]] = saved
        log(f"[{name}] resuming: {len(done)} question(s) already done")
    else:
        partial.unlink(missing_ok=True)

    rows = []
    for index, question in enumerate(questions, start=1):
        if question["id"] in done:
            rows.append(done[question["id"]])
            continue
        try:
            row = evaluate_question(question, config, llm, results_dir / "runs" / name, datasets_dir)
        except EvalAborted:
            log(f"[{name}] stopped at {index}/{len(questions)} ({question['id']}); "
                f"{len(rows)} question(s) saved for --resume")
            raise
        rows.append(row)
        with open(partial, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        mark = {True: "correct", False: "WRONG", None: "open"}[row["correct"]]
        note = f" ({row['error']})" if row["error"] else ""
        log(f"[{name}] {index}/{len(questions)} {row['id']}: {mark}, "
            f"{row['attempts']} attempts, {row['tokens']:,} tokens, {row['latency_s']:.0f}s{note}")
    result = write_results(name, config, model, rows, results_dir)
    partial.unlink(missing_ok=True)
    if use_mlflow:
        note = log_to_mlflow(result, results_dir)
        if note:
            log(f"[{name}] {note}")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate the agent on eval/questions.jsonl.")
    parser.add_argument("--config", choices=[*CONFIGS, "all"], default="full")
    parser.add_argument("--questions", default=str(QUESTIONS_PATH))
    parser.add_argument("--limit", type=int, help="only the first N questions")
    parser.add_argument("--ids", nargs="+", help="only these question ids")
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--resume", action="store_true",
                        help="continue a config that was cut short, reusing its saved questions")
    parser.add_argument("--summary-only", action="store_true", help="rebuild summary.md and exit")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")

    if args.summary_only:
        print(f"Wrote {write_summary()}")
        return 0

    questions = load_questions(Path(args.questions))
    if args.ids:
        questions = [q for q in questions if q["id"] in set(args.ids)]
    if args.limit:
        questions = questions[: args.limit]
    if not questions:
        print("error: no questions selected", file=sys.stderr)
        return 1
    missing = [q["id"] for q in questions if q["answer_type"] != "open" and q.get("expected") is None]
    if missing:
        print(f"error: no expected value for {missing}. Run `python -m eval.reference_answers` first.",
              file=sys.stderr)
        return 1

    from agent.llm import get_llm

    try:
        llm = get_llm()
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    model = getattr(llm, "model_name", "unknown")

    for name in (list(CONFIGS) if args.config == "all" else [args.config]):
        try:
            result = run_config(name, questions, llm, model, use_mlflow=not args.no_mlflow,
                                resume=args.resume)
        except EvalAborted as exc:
            print(f"error: the provider refused further calls, so the evaluation stopped.\n{exc}\n"
                  "Finished questions are saved. Run the same command with --resume once the "
                  "limit has reset.", file=sys.stderr)
            print(f"Wrote {write_summary()} (completed configs only)")
            return 2
        accuracy = result["metrics"]["accuracy"]
        print(f"[{name}] accuracy: {_cell(accuracy, 'pct')} "
              f"({result['metrics']['correct']}/{result['metrics']['scored_questions']})")
    print(f"Wrote {write_summary()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
