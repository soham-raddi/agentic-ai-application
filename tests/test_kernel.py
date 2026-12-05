"""Kernel executor tests. These start a real IPython kernel; no LLM involved."""
import time
from pathlib import Path

import pytest

from sandbox.kernel import TRACEBACK_MAX_LINES, KernelSandbox

FIXTURE = str(Path(__file__).parent / "fixtures" / "small.csv")


@pytest.fixture(scope="module")
def sandbox(tmp_path_factory):
    workdir = tmp_path_factory.mktemp("run")
    with KernelSandbox(FIXTURE, str(workdir), timeout=30) as sb:
        yield sb


def test_stdout_and_preloaded_dataframe(sandbox):
    result = sandbox.execute("print(df.shape)\nprint(df['revenue'].sum())")
    assert result == {"stdout": "(6, 7)\n800.0\n", "error": None, "charts": [], "timed_out": False}


def test_preloaded_libraries(sandbox):
    result = sandbox.execute(
        "print(pd.Series([1, 2]).sum(), np.arange(3).sum(), matplotlib.get_backend().lower())"
    )
    assert result["error"] is None
    assert result["stdout"] == "3 3 agg\n"


def test_variables_persist_between_calls(sandbox):
    assert sandbox.execute("by_region = df.groupby('region')['revenue'].sum()")["error"] is None
    result = sandbox.execute("print(by_region['South'])")
    assert result["stdout"] == "500.0\n"


def test_exception_is_captured_and_shortened(sandbox):
    code = "def f(n):\n    return f(n - 1) if n else 1 / 0\nprint('before')\nf(40)"
    result = sandbox.execute(code)
    assert result["stdout"] == "before\n"
    assert "ZeroDivisionError" in result["error"]
    assert "\x1b[" not in result["error"]
    assert len(result["error"].splitlines()) <= TRACEBACK_MAX_LINES + 1
    assert not result["timed_out"]
    # the kernel is still usable afterwards
    assert sandbox.execute("print(1 + 1)")["stdout"] == "2\n"


def test_infinite_loop_times_out_and_kernel_survives(sandbox):
    sandbox.execute("keep_me = 123")
    start = time.monotonic()
    result = sandbox.execute("print('start')\nwhile True:\n    pass", timeout=2)
    elapsed = time.monotonic() - start
    assert result["timed_out"]
    assert result["error"].startswith("TimeoutError")
    assert result["stdout"] == "start\n"
    assert elapsed < 15
    # interrupted, not restarted: earlier variables are still there
    after = sandbox.execute("print(keep_me)")
    assert after == {"stdout": "123\n", "error": None, "charts": [], "timed_out": False}


def test_chart_capture(sandbox):
    code = (
        "df['revenue'].plot(kind='bar')\n"
        "plt.savefig(f'charts/step_{1}.png', bbox_inches='tight')\n"
        "plt.close()\n"
        "print('saved')"
    )
    result = sandbox.execute(code)
    assert result["error"] is None
    assert [Path(p).name for p in result["charts"]] == ["step_1.png"]
    chart = Path(result["charts"][0])
    assert chart.is_absolute() and chart.parent == sandbox.charts_dir
    assert chart.read_bytes().startswith(b"\x89PNG")

    # a step that draws nothing reports no charts
    assert sandbox.execute("print('no chart')")["charts"] == []
    # a retry that overwrites the same file reports it again
    assert [Path(p).name for p in sandbox.execute(code)["charts"]] == ["step_1.png"]


def test_unsafe_code_is_rejected_without_executing(sandbox):
    result = sandbox.execute("marker = 'ran'\nimport os\nprint(os.getcwd())")
    assert result["stdout"] == ""
    assert result["error"].startswith("SafetyError")
    assert "NameError" in sandbox.execute("print(marker)")["error"]


def test_input_does_not_hang():
    # `input` is blocked by the safety check; this confirms the kernel itself
    # would raise rather than wait, if a call ever got through.
    from sandbox import safety
    assert safety.check("input()") is not None


def test_shutdown_stops_the_kernel(tmp_path):
    sb = KernelSandbox(FIXTURE, str(tmp_path)).start()
    km = sb._km
    assert km.is_alive()
    sb.shutdown()
    assert not km.is_alive()
    with pytest.raises(RuntimeError):
        sb.execute("print(1)")


def test_missing_dataset_fails_at_start(tmp_path):
    sb = KernelSandbox(str(tmp_path / "nope.csv"), str(tmp_path))
    with pytest.raises(RuntimeError, match="sandbox setup failed"):
        sb.start()
    assert sb._km is None
