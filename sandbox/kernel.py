"""Persistent Jupyter kernel executor (SPEC §5.4).

One kernel per run, so variables persist between steps like a notebook.

    with KernelSandbox("data.csv", workdir="runs/abc") as sb:
        result = sb.execute("print(df.shape)")
        # {"stdout": "(891, 12)\n", "error": None, "charts": [], "timed_out": False}
"""
from __future__ import annotations

import json
import queue
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import TypedDict

from jupyter_client.kernelspec import KernelSpec
from jupyter_client.manager import KernelManager

from sandbox import safety

DEFAULT_TIMEOUT = 30.0
STARTUP_TIMEOUT = 60.0
INTERRUPT_GRACE = 10.0     # how long to wait for the kernel to react to an interrupt
TRACEBACK_MAX_LINES = 15
STDOUT_MAX_CHARS = 20_000
CHARTS_DIRNAME = "charts"

_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

_SETUP = """\
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
df = pd.read_csv({path!r})
"""


# Defined once per kernel; `inspect_variable` calls it to describe a result.
_PROBE = """
def _sandbox_probe(_name):
    import json
    if _name not in globals():
        print(json.dumps({"exists": False}))
        return
    v = globals()[_name]
    info = {"exists": True, "type": type(v).__name__}
    if isinstance(v, (pd.DataFrame, pd.Series)):
        info["empty"] = bool(v.empty)
        info["all_nan"] = bool(not v.empty and v.isna().to_numpy().all())
        mins = {}
        if isinstance(v, pd.DataFrame):
            numeric = v.select_dtypes("number")
            for col in list(numeric.columns)[:50]:
                m = numeric[col].min()
                if m == m:
                    mins[str(col)] = float(m)
        elif v.name is not None and pd.api.types.is_numeric_dtype(v) and not v.empty:
            m = v.min()
            if m == m:
                mins[str(v.name)] = float(m)
        info["mins"] = mins
    elif isinstance(v, (float, np.floating)):
        info["all_nan"] = bool(v != v)
    print(json.dumps(info))
"""


class ExecResult(TypedDict):
    stdout: str
    error: str | None
    charts: list[str]      # absolute paths of chart files created or rewritten
    timed_out: bool


def _shorten_traceback(lines: list[str]) -> str:
    text = _ANSI.sub("", "\n".join(lines))
    kept = text.splitlines()
    if len(kept) > TRACEBACK_MAX_LINES:
        kept = ["..."] + kept[-TRACEBACK_MAX_LINES:]
    return "\n".join(kept)


class KernelSandbox:
    def __init__(self, dataset_path: str, workdir: str, timeout: float = DEFAULT_TIMEOUT):
        self.dataset_path = str(Path(dataset_path).resolve())
        self.workdir = Path(workdir).resolve()
        self.charts_dir = self.workdir / CHARTS_DIRNAME
        self.timeout = timeout
        self._km: KernelManager | None = None
        self._kc = None

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> "KernelSandbox":
        if self._km is not None:
            return self
        self.charts_dir.mkdir(parents=True, exist_ok=True)
        km = KernelManager()
        # Pin the kernel to this interpreter. Looking up the "python3"
        # kernelspec could pick a user-installed spec for another Python.
        km._kernel_spec = KernelSpec(
            argv=[sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            display_name="sandbox",
            language="python",
        )
        # The kernel's own stderr is only startup noise (code errors and
        # prints come back over the message channel), so it is discarded.
        km.start_kernel(cwd=str(self.workdir), stderr=subprocess.DEVNULL)
        self._km = km
        try:
            self._connect()
        except Exception:
            self.shutdown()
            raise
        return self

    def _connect(self) -> None:
        self._kc = self._km.client()
        self._kc.start_channels()
        self._kc.wait_for_ready(timeout=STARTUP_TIMEOUT)
        result = self._run(_SETUP.format(path=self.dataset_path) + _PROBE, STARTUP_TIMEOUT)
        if result["error"]:
            raise RuntimeError(f"sandbox setup failed:\n{result['error']}")
        self._enter_workdir()

    def set_workdir(self, workdir: str) -> None:
        """Move the kernel to another folder. Charts are saved under it from now on.

        Used for follow-up questions, so each question's charts get their own folder.
        """
        self.workdir = Path(workdir).resolve()
        self.charts_dir = self.workdir / CHARTS_DIRNAME
        if self._km is not None:
            self._enter_workdir()

    def _enter_workdir(self) -> None:
        self.charts_dir.mkdir(parents=True, exist_ok=True)
        # Internal code, so it does not go through the safety check. It uses
        # __import__ so that no `os` name is left behind for generated code.
        result = self._run(f"__import__('os').chdir({str(self.workdir)!r})", 10)
        if result["error"]:
            raise RuntimeError(f"could not enter {self.workdir}:\n{result['error']}")

    def shutdown(self) -> None:
        if self._kc is not None:
            self._kc.stop_channels()
            self._kc = None
        if self._km is not None:
            self._km.shutdown_kernel(now=True)
            self._km = None

    def __enter__(self) -> "KernelSandbox":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.shutdown()

    # -- execution ---------------------------------------------------------

    def execute(self, code: str, timeout: float | None = None) -> ExecResult:
        """Safety-check then run `code`. Never raises for errors in the code itself."""
        if self._km is None:
            raise RuntimeError("sandbox is not started")
        safety_error = safety.check(code)
        if safety_error:
            return ExecResult(stdout="", error=safety_error, charts=[], timed_out=False)
        before = self._chart_mtimes()
        result = self._run(code, self.timeout if timeout is None else timeout)
        after = self._chart_mtimes()
        result["charts"] = sorted(p for p, m in after.items() if before.get(p) != m)
        return result

    def inspect_variable(self, name: str) -> dict:
        """Describe a variable in the kernel, for the critic's deterministic checks.

        Returns {} if it cannot be inspected, {"exists": False} if undefined,
        otherwise {"exists", "type"} plus, for a DataFrame/Series, "empty",
        "all_nan" and "mins" (minimum of each numeric column, by name).
        """
        if self._km is None or not name.isidentifier():
            return {}
        result = self._run(f"_sandbox_probe({name!r})", 10)
        if result["error"]:
            return {}
        try:
            return json.loads(result["stdout"].strip().splitlines()[-1])
        except (ValueError, IndexError):
            return {}

    def _chart_mtimes(self) -> dict[str, int]:
        return {
            str(p): p.stat().st_mtime_ns
            for p in self.charts_dir.glob("*")
            if p.is_file()
        }

    def _run(self, code: str, timeout: float) -> ExecResult:
        msg_id = self._kc.execute(code, store_history=False, allow_stdin=False)
        stdout, error, finished = self._collect(msg_id, time.monotonic() + timeout)
        timed_out = not finished
        if timed_out:
            self._km.interrupt_kernel()
            more, _, stopped = self._collect(msg_id, time.monotonic() + INTERRUPT_GRACE)
            stdout += more
            error = f"TimeoutError: execution exceeded {timeout:g} s and was interrupted."
            if not stopped:
                # The code ignored the interrupt (e.g. stuck in C code).
                # A fresh kernel is the only way back; variables are lost.
                self._restart()
                error += " The kernel had to be restarted; variables from earlier steps are gone."
        text = "".join(stdout)
        if len(text) > STDOUT_MAX_CHARS:
            text = text[:STDOUT_MAX_CHARS] + "\n... [stdout truncated]"
        return ExecResult(stdout=text, error=error, charts=[], timed_out=timed_out)

    def _collect(self, msg_id: str, deadline: float) -> tuple[list[str], str | None, bool]:
        """Read output for `msg_id` until the kernel goes idle or the deadline passes.

        Returns (stdout chunks, error, finished).
        """
        stdout: list[str] = []
        error: str | None = None
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return stdout, error, False
            try:
                msg = self._kc.get_iopub_msg(timeout=remaining)
            except queue.Empty:
                return stdout, error, False
            if msg["parent_header"].get("msg_id") != msg_id:
                continue
            kind, content = msg["msg_type"], msg["content"]
            if kind == "stream" and content["name"] == "stdout":
                stdout.append(content["text"])
            elif kind == "error":
                error = _shorten_traceback(content["traceback"])
            elif kind == "status" and content["execution_state"] == "idle":
                return stdout, error, True

    def _restart(self) -> None:
        self._kc.stop_channels()
        self._km.restart_kernel(now=True)
        self._connect()
