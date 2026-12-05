"""Sandbox node: thin wrapper that runs the drafted code in the run's kernel."""
from __future__ import annotations

from agent.state import AgentState
from sandbox.kernel import KernelSandbox

# The live kernel of each run in progress, keyed by run id. `run_agent` adds
# the kernel before the graph starts and removes it when the run ends. It is
# kept here, not in state, because state is checkpointed and a kernel cannot
# be serialised.
SANDBOXES: dict[str, KernelSandbox] = {}


def sandbox_node(state: AgentState) -> dict:
    sandbox = SANDBOXES[state["run_id"]]
    draft = dict(state["draft"])
    result = sandbox.execute(draft["code"])
    draft.update(
        stdout=result["stdout"],
        error=result["error"],
        charts=result["charts"],
        timed_out=result["timed_out"],
        result_info={},
    )
    # Describe the result variable so the critic can spot empty/all-NaN results.
    if not result["error"] and draft.get("result_variable"):
        draft["result_info"] = sandbox.inspect_variable(draft["result_variable"])
    return {"draft": draft}
