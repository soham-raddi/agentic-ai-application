"""Graph wiring and routing (SPEC §6, §5.6).

    profiler -> planner -> coder -> sandbox -> critic --retry--> coder
                   ^         ^                    |
                   |         |                    +--step failed--> planner (replan)
                   |         |              pass / give up
                   |         |                    v
                   |         +---- more steps -- advance -- done --> reporter -> END

A step fails when the critic says "replan" or its attempts run out. The first
time that happens the planner revises the rest of the plan; after MAX_REPLANS
the step is marked failed and the run moves on.

Every node is a plain function `node(state) -> dict`. Routers only read
state. All state changes for moving on (step counter, retry counter, failed
steps) happen in the `advance` node.
"""
from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from agent.nodes.coder import coder_node
from agent.nodes.critic import critic_node
from agent.nodes.planner import planner_node
from agent.nodes.profiler import profiler_node
from agent.nodes.reporter import reporter_node
from agent.nodes.sandbox_node import sandbox_node
from agent.state import AgentState

MAX_ATTEMPTS = 3  # attempts per step before the step has failed
MAX_REPLANS = 1   # plan revisions per run; keeps the cost of a hard question bounded


def advance_node(state: AgentState) -> dict:
    """Leave the current step: mark it failed if it did not pass, move to the next."""
    update = {"current_step": state["current_step"] + 1, "retry_count": 0, "draft": {}}
    last = state["history"][-1]
    if last["critic_verdict"] != "pass":
        update["failed_steps"] = [*state.get("failed_steps", []), last["step_id"]]
    return update


def route_after_critic(state: AgentState) -> str:
    last = state["history"][-1]
    if last["critic_verdict"] == "pass":
        return "advance"
    if last["critic_verdict"] == "retry" and state["retry_count"] < MAX_ATTEMPTS:
        return "coder"
    # The step has failed: the critic said "replan", or its attempts ran out.
    can_replan = (state.get("config") or {}).get("replan", True)
    if can_replan and state.get("replan_count", 0) < MAX_REPLANS:
        return "planner"
    return "advance"  # give up on this step; `advance` marks it failed


def route_after_advance(state: AgentState) -> str:
    return "reporter" if state["current_step"] >= len(state["plan"]) else "coder"


def build_graph(approve_plan: bool = False):
    """Build and compile the agent graph.

    With approve_plan=True the graph pauses after the planner so a person can
    review or edit the plan; the run continues when it is resumed.
    """
    graph = StateGraph(AgentState)
    graph.add_node("profiler", profiler_node)
    graph.add_node("planner", planner_node)
    graph.add_node("coder", coder_node)
    graph.add_node("sandbox", sandbox_node)
    graph.add_node("critic", critic_node)
    graph.add_node("advance", advance_node)
    graph.add_node("reporter", reporter_node)

    graph.add_edge(START, "profiler")
    graph.add_edge("profiler", "planner")
    graph.add_edge("planner", "coder")
    graph.add_edge("coder", "sandbox")
    graph.add_edge("sandbox", "critic")
    graph.add_conditional_edges(
        "critic", route_after_critic,
        {"coder": "coder", "advance": "advance", "planner": "planner"},
    )
    graph.add_conditional_edges(
        "advance", route_after_advance, {"coder": "coder", "reporter": "reporter"}
    )
    graph.add_edge("reporter", END)

    # The checkpointer is what lets a paused run be resumed.
    return graph.compile(
        checkpointer=MemorySaver(),
        interrupt_after=["planner"] if approve_plan else None,
    )
