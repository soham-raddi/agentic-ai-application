"""Planner node (SPEC §5.2): question + profile -> 3-6 checkable steps.

It is also where replanning happens (v2). When the graph comes back here
after a step has failed, the planner keeps the steps that passed and writes
new ones to replace the failed step and everything after it.
"""
from __future__ import annotations

from agent import llm, prompts
from agent.models import MAX_PLAN_STEPS, Plan, RevisedPlan
from agent.nodes.coder import summarise_previous
from agent.state import AgentState


def tidy_step(text: str) -> str:
    """Drop a "Step 3:" label the model sometimes puts in front of a step."""
    text = text.strip()
    label, colon, rest = text.partition(":")
    words = label.split()
    if colon and len(words) == 2 and words[0].lower() == "step" and words[1].isdigit():
        text = rest.strip()
    return text


def planner_node(state: AgentState) -> dict:
    history = state["history"]
    if history and history[-1]["critic_verdict"] != "pass":
        return revise_plan(state)

    messages = [
        ("system", prompts.PLANNER_SYSTEM),
        ("human", prompts.PLANNER_USER.format(
            question=state["question"],
            profile=prompts.format_profile(state["profile"]),
            earlier=prompts.format_previous_turns(state.get("previous_turns") or []),
        )),
    ]
    plan = llm.structured_call(llm.get_llm(), Plan, messages)
    steps = [tidy_step(s) for s in plan.steps if s.strip()]
    return {"plan": steps, "current_step": 0, "retry_count": 0}


def build_replan_messages(state: AgentState) -> list[tuple[str, str]]:
    failed = state["history"][-1]
    kept = state["plan"][: state["current_step"]]
    discarded = state["plan"][state["current_step"] + 1:]
    attempts = [r for r in state["history"] if r["step_id"] == failed["step_id"] and r["goal"] == failed["goal"]]
    problem = "\n".join(p for p in (failed["error"], failed["critic_feedback"]) if p)
    user = prompts.REPLAN_USER.format(
        question=state["question"],
        profile=prompts.format_profile(state["profile"]),
        previous=summarise_previous(state["history"]),
        step_id=failed["step_id"],
        goal=failed["goal"],
        attempts=len(attempts),
        problem=problem,
        discarded="\n".join(f"- {goal}" for goal in discarded) or "(none)",
    )
    system = prompts.REPLAN_SYSTEM.format(max_steps=MAX_PLAN_STEPS - len(kept))
    return [("system", system), ("human", user)]


def revise_plan(state: AgentState) -> dict:
    """Keep the steps that passed; replace the failed step and the ones after it."""
    kept = state["plan"][: state["current_step"]]
    revised = llm.structured_call(llm.get_llm(), RevisedPlan, build_replan_messages(state))
    new_steps = [tidy_step(s) for s in revised.steps if s.strip()]
    new_steps = new_steps[: MAX_PLAN_STEPS - len(kept)]  # the whole plan stays within the limit
    return {
        "plan": kept + new_steps,
        "retry_count": 0,  # `current_step` is unchanged: it now points at the first new step
        "draft": {},
        "replan_count": state.get("replan_count", 0) + 1,
    }
