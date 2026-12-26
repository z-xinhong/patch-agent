"""Coordinate tool specialists after the chat graph selects AGENT."""

from __future__ import annotations

import time
from itertools import groupby

from app.agents.nodes.executor import READ_FALLBACKS, executor_node
from app.agents.nodes.planner import Planner, planner_node
from app.agents.state import AgentState
from app.config.settings import Settings
from app.schemas.agent import PlanStep, ToolResult
from app.schemas.common import LatencyBreakdown
from app.tools.registry import ToolRegistry

_TOOL_SPECIALISTS = {
    "get_order": "orders",
    "get_order_items": "orders",
    "track_shipment": "orders",
    "cancel_order": "orders",
    "get_refund_status": "aftersales",
    "create_return_request": "aftersales",
    "create_refund_request": "aftersales",
    "search_products": "products",
    "get_product_detail": "products",
    "recommend_products": "products",
    "check_inventory": "products",
    "get_coupon": "policy",
    "get_warranty": "policy",
    "search_knowledge": "policy",
}


def _specialist(step: PlanStep) -> str:
    name = step.tool_name or ""
    return _TOOL_SPECIALISTS.get(name, name)


def _executable_steps(state: AgentState, settings: Settings) -> list[PlanStep]:
    plan = state.get("plan")
    if plan is None or state.get("pending_action"):
        return []
    remaining_steps = max(0, settings.max_agent_steps - (state.get("step_count") or 0))
    limit = min(settings.max_tool_calls, remaining_steps)
    return [step for step in plan.steps if step.tool_name][:limit]


async def coordinate_agent(state: AgentState, *, planner: Planner) -> dict:
    if state.get("aftersale_turn"):
        # The workflow resolves goals against the order before choosing its execution path.
        return {}
    return await planner_node(state, planner)


def execution_node(state: AgentState, *, settings: Settings) -> str:
    if state.get("aftersale_turn"):
        return "handle_aftersales"
    specialists = {_specialist(step) for step in _executable_steps(state, settings)}
    return "execute_multi_agent" if len(specialists) > 1 else "execute_tools"


async def execute_multi_agent(
    state: AgentState, *, registry: ToolRegistry, settings: Settings
) -> dict:
    plan = state.get("plan")
    assert plan is not None
    started = time.perf_counter()
    results: list[ToolResult] = []
    step_count = state.get("step_count") or 0
    for _, specialist_steps in groupby(_executable_steps(state, settings), key=_specialist):
        # Preserve plan order and serialize access to the request-scoped DB session.
        steps = list(specialist_steps)
        names = {step.tool_name for step in steps if step.tool_name}
        fallbacks = {name for tool in names for name in READ_FALLBACKS.get(tool, [])}
        worker_registry = ToolRegistry()
        for tool in registry.all():
            if tool.name in names or tool.name in fallbacks:
                worker_registry.register(tool)
        subplan = plan.model_copy(update={"steps": steps})
        batch = await executor_node(
            {**state, "plan": subplan, "step_count": step_count},
            registry=worker_registry,
            settings=settings,
        )
        results.extend(batch["tool_results"])
        step_count = batch["step_count"]
    latency = state.get("latency") or LatencyBreakdown()
    latency.tool_ms = (time.perf_counter() - started) * 1000
    return {"tool_results": results, "step_count": step_count, "latency": latency}
