"""Validate dependencies and run ready tasks concurrently."""

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from graphlib import TopologicalSorter
from typing import TypeVar

from app.aftersales.schemas import TaskNode, TaskPlan

Result = TypeVar("Result")


async def run_task_plan(
    plan: TaskPlan,
    execute: Callable[[TaskNode, Mapping[str, Result]], Awaitable[Result]],
) -> dict[str, Result]:
    nodes = {node.id: node for node in plan.nodes}
    if len(nodes) != len(plan.nodes):
        raise ValueError("duplicate task ID")
    if plan.result_node_id not in nodes:
        raise ValueError("missing result node")
    dependencies = {node.id: node.depends_on for node in plan.nodes}
    for node_id, parents in dependencies.items():
        missing = set(parents) - nodes.keys()
        if missing:
            raise ValueError(f"task {node_id} has missing dependencies: {sorted(missing)}")
    sorter = TopologicalSorter(dependencies)
    sorter.prepare()

    results: dict[str, Result] = {}
    running: dict[asyncio.Future[Result], str] = {}
    try:
        while sorter.is_active():
            for node_id in sorter.get_ready():
                inputs = {parent: results[parent] for parent in dependencies[node_id]}
                scheduled = asyncio.ensure_future(execute(nodes[node_id], inputs))
                running[scheduled] = node_id
            completed, _ = await asyncio.wait(running, return_when=asyncio.FIRST_COMPLETED)
            for task in completed:
                node_id = running[task]
                results[node_id] = task.result()
                sorter.done(node_id)
                del running[task]
    finally:
        for task in running:
            task.cancel()
        if running:
            await asyncio.gather(*running, return_exceptions=True)
    return results
