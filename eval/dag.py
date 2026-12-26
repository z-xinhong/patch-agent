"""Exercise the actual scheduler with reproducible graphs and synthetic work."""

import asyncio
import time
from collections.abc import Mapping
from graphlib import TopologicalSorter

from app.aftersales.scheduler import run_task_plan
from app.aftersales.schemas import NodeKind, Route, TaskNode, TaskPlan
from eval.metrics import percentile


def _plan(shape: str, size: int) -> TaskPlan:
    parents: list[tuple[str, ...]] = [()]
    for index in range(1, size):
        deps: tuple[str, ...]
        if shape == "chain":
            deps = (str(index - 1),)
        elif shape == "fan_out":
            deps = ("0",)
        elif shape == "diamond":
            deps = ("0",) if index < size - 1 else tuple(str(i) for i in range(1, index))
        elif shape == "layered":
            deps = tuple(str(i) for i in range(max(0, (index - 3) // 3 * 3), index // 3 * 3))
        else:
            deps = ()
        parents.append(deps)
    if shape == "cycle":
        parents[0], parents[1] = ("1",), ("0",)
    if shape == "missing":
        parents[0] = ("missing",)
    nodes = tuple(
        TaskNode(id=str(index), kind=NodeKind.CHECK_GOALS, depends_on=deps)
        for index, deps in enumerate(parents)
    )
    if shape == "duplicate":
        nodes = (*nodes, nodes[0])
    return TaskPlan(
        route=Route.DAG,
        nodes=nodes,
        result_node_id="missing" if shape == "missing_result" else str(size - 1),
    )


async def _run(plan: TaskPlan, *, serial: bool, invalid: bool = False) -> dict:
    finished: set[str] = set()
    started: list[str] = []
    running = peak = 0

    async def execute(node: TaskNode, inputs: Mapping[str, str]) -> str:
        nonlocal running, peak
        assert node.id not in started
        assert set(node.depends_on) <= finished
        assert inputs == {parent: parent for parent in node.depends_on}
        started.append(node.id)
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.002 + int(node.id) % 3 * 0.001)
        running -= 1
        finished.add(node.id)
        return node.id

    before = time.perf_counter()
    try:
        if serial:
            by_id = {node.id: node for node in plan.nodes}
            results: dict[str, str] = {}
            for node_id in TopologicalSorter(
                {n.id: n.depends_on for n in plan.nodes}
            ).static_order():
                node = by_id[node_id]
                results[node_id] = await execute(
                    node, {parent: results[parent] for parent in node.depends_on}
                )
        else:
            results = await run_task_plan(plan, execute)
        passed = not invalid and results == {node.id: node.id for node in plan.nodes}
    except ValueError:
        passed = invalid and not started
    except AssertionError:
        passed = False
    return {
        "passed": passed,
        "peak": peak,
        "duration_ms": round((time.perf_counter() - before) * 1000, 2),
    }


async def eval_dag() -> dict:
    details: list[dict] = []
    for shape in ("chain", "fan_out", "diamond", "independent", "layered"):
        for size in range(3, 13):
            plan = _plan(shape, size)
            serial = await _run(plan, serial=True)
            dag = await _run(plan, serial=False)
            details.append({"shape": shape, "size": size, "dag": dag, "serial": serial})
    for shape in ("cycle", "missing", "duplicate", "missing_result"):
        for size in range(3, 7):
            dag = await _run(_plan(shape, size), serial=False, invalid=True)
            details.append({"shape": shape, "size": size, "dag": dag})
    by_shape = {}
    for shape in dict.fromkeys(row["shape"] for row in details):
        rows = [row for row in details if row["shape"] == shape]
        by_shape[shape] = {
            "n": len(rows),
            "passed": sum(row["dag"]["passed"] for row in rows),
            "dag_p50_ms": percentile([row["dag"]["duration_ms"] for row in rows], 50),
            "serial_p50_ms": percentile(
                [row["serial"]["duration_ms"] for row in rows if "serial" in row], 50
            )
            if "serial" in rows[0]
            else None,
            "peak": max(row["dag"]["peak"] for row in rows),
        }
    return {
        "n": len(details),
        "passed": sum(row["dag"]["passed"] for row in details),
        "by_shape": by_shape,
        "details": details,
    }
