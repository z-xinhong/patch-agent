"""Compare fixed serial aftersales against adaptive orchestration on identical inputs."""

from __future__ import annotations

import asyncio
import time
from collections import defaultdict
from typing import Any
from unittest.mock import patch

from app.aftersales.planning import CoordinatorAgent
from app.aftersales.schemas import (
    AftersaleGoal,
    GoalDependency,
    NodeKind,
    PreviewRequest,
    ResumeWorkflow,
    Route,
    TaskNode,
    TaskPlan,
    WorkflowRevision,
)
from app.config.settings import Settings
from app.core.exceptions import AppError
from app.services.container import build_container
from eval.metrics import percentile


class FixedSerialCoordinator(CoordinatorAgent):
    """Single fixed template with independent checks and no conditional edges."""

    async def plan(
        self, goals: list[AftersaleGoal], *, dependencies: tuple[GoalDependency, ...] | None = None
    ) -> TaskPlan:
        plan = await super().plan(goals, dependencies=dependencies)
        if plan.route != Route.DAG:
            return plan
        order = plan.nodes[0]
        check = TaskNode(
            id="check",
            kind=NodeKind.CHECK_GOALS,
            depends_on=(order.id,),
            goal_indices=tuple(range(len(goals))),
        )
        return plan.model_copy(
            update={"route": Route.TEMPLATE, "nodes": (order, check), "result_node_id": check.id}
        )


def _key(action: str, line_id: str) -> str:
    return f"{action}:{line_id}"


async def _run_case(row: dict, settings: Settings, *, live: bool, fixed: bool) -> dict:
    container = await build_container(settings, seed=True)
    service = container.aftersale_workflow_service
    generate = container.llm.generate
    coordinator = container.aftersale_preview_service._coordinator
    planner = FixedSerialCoordinator().plan if fixed else coordinator.plan
    provider_calls = 0

    async def counted_generate(*args: Any, **kwargs: Any):
        nonlocal provider_calls
        provider_calls += int(live)
        return await generate(*args, **kwargs)

    goals = [
        AftersaleGoal.model_validate(
            {
                "action": entry[0],
                "line_id": entry[1],
                "return_kind": entry[2] if len(entry) > 2 else None,
            }
        )
        for entry in row["goals"]
    ]
    request = PreviewRequest(
        user_id="u_demo",
        order_id="ORD20001",
        message=row["query"] if live else None,
        goals=None if live else goals,
    )
    expected_goals = sorted(_key(goal.action, goal.line_id) for goal in goals)
    expected_edges = sorted(row.get("edges", []))

    async def plan_case(goals: list[AftersaleGoal], *, dependencies=None) -> TaskPlan:
        if not live and expected_edges:
            indices = {_key(goal.action, goal.line_id): index for index, goal in enumerate(goals)}
            dependencies = tuple(
                GoalDependency(prerequisite=indices[parent], dependent=indices[child])
                for parent, child in expected_edges
            )
        return await planner(goals, dependencies=dependencies)

    expected_route = "template" if fixed and row["route"] == "dag" else row["route"]
    actual: dict[str, Any] = {}
    error = None
    started = time.perf_counter()
    try:
        with (
            patch.object(container.llm, "generate", counted_generate),
            patch.object(coordinator, "plan", plan_case),
        ):
            initial = await service.start(request)
            checks_by_node = {
                node.id: [
                    _key(
                        initial.preview.goals[i].goal.action, initial.preview.goals[i].goal.line_id
                    )
                    for i in node.goal_indices
                ]
                for node in initial.preview.plan.nodes
            }
            actual.update(
                route=initial.preview.plan.route.value,
                plan_source=initial.preview.plan.source,
                goals=sorted(_key(g.goal.action, g.goal.line_id) for g in initial.preview.goals),
                blocked=sorted(
                    _key(g.goal.action, g.goal.line_id)
                    for g in initial.preview.goals
                    if g.status == "blocked"
                ),
                followups={
                    _key(initial.preview.goals[f.goal_index].goal.action, f.line_id): sorted(
                        f.fields
                    )
                    for f in initial.preview.follow_ups
                },
                edges=sorted(
                    [parent, child]
                    for node in initial.preview.plan.nodes
                    for dependency in node.depends_on
                    for parent in checks_by_node[dependency]
                    for child in checks_by_node[node.id]
                ),
                early_quote=bool(initial.preview.follow_ups and initial.quote),
            )
            final = initial
            answers = {
                "proof_reference": "EVAL-PROOF-001",
                "resalable": True,
                "return_kind": "quality",
            }
            for _ in range(3):
                inputs = [
                    {
                        "goal_index": followup.goal_index,
                        **{field: answers[field] for field in followup.fields if field in answers},
                    }
                    for followup in final.preview.follow_ups
                    if any(field in answers for field in followup.fields)
                ]
                if not inputs:
                    break
                final = await service.resume(
                    initial.workflow_id,
                    ResumeWorkflow.model_validate(
                        {
                            "user_id": request.user_id,
                            "revision": final.revision,
                            "inputs": inputs,
                        }
                    ),
                )
            actual["policies"] = {
                _key(g.goal.action, g.goal.line_id): [c.section for c in g.decision.citations]
                for g in final.preview.goals
                if g.decision and g.decision.citations
            }
            actual["quotes"] = {
                _key(line.action, line.line_id): line.refund_cents
                for line in (final.quote.lines if final.quote else [])
            }
            actual["total_cents"] = final.quote.total_cents if final.quote else 0
            actual["receipts"] = {}
            actual["idempotent"] = None
            if final.quote:
                confirmation = WorkflowRevision(user_id=request.user_id, revision=final.revision)
                confirmed = await service.confirm(
                    final.workflow_id,
                    confirmation,
                )
                assert confirmed.receipt is not None
                actual["receipts"] = {
                    _key(item.action, item.line_id): item.status for item in confirmed.receipt.items
                }
                repeated = await service.confirm(final.workflow_id, confirmation)
                actual["idempotent"] = repeated.receipt == confirmed.receipt
    except AppError as exc:
        error = {"code": exc.error_code.value, "message": exc.message}
    finally:
        latency = (time.perf_counter() - started) * 1000
        await container.aclose()
    expected = {
        "goals": expected_goals,
        "edges": expected_edges,
        "early_quote": False,
        "route": expected_route,
        "blocked": sorted(row["blocked"]),
        "followups": row["followups"],
        "policies": row["policies"],
        "quotes": row["quotes"],
        "total_cents": sum(row["quotes"].values()),
        "receipts": row["receipts"],
        "idempotent": True if row["receipts"] else None,
    }
    checks = {name: actual.get(name) == value for name, value in expected.items()}
    checks["policies"] = set(actual.get("policies", {})) == set(row["policies"]) and all(
        section in actual["policies"][goal] for goal, section in row["policies"].items()
    )
    return {
        "id": row["id"],
        "group": row["group"],
        "scenario": row.get("scenario", row["id"]),
        "passed": error is None and all(checks.values()),
        "checks": checks,
        "expected": expected,
        "actual": actual,
        "error": error,
        "latency_ms": round(latency, 1),
        "model_calls": provider_calls,
    }


async def eval_aftersales(rows: list[dict], *, llm: bool, sample: bool = False) -> dict:
    overrides: dict[str, Any] = {
        "app_env": "testing",
        "database_url": "sqlite+aiosqlite:///:memory:",
        "redis_url": "",
        "qdrant_url": "",
    }
    if not llm:
        overrides["deepseek_api_key"] = ""
    settings = Settings(**overrides)
    if llm and not settings.llm_configured:
        raise SystemExit("DEEPSEEK_API_KEY missing")
    cases = [row for row in rows if not sample or row["live_sample"]]
    jobs = 5 if llm else 1
    report: dict[str, Any] = {
        "backend": settings.deepseek_model if llm else "offline",
        "input_mode": "natural_language" if llm else "structured_with_gold_dependencies",
        "concurrency": jobs,
        "baseline": "fixed serial template with no conditional edges",
        "skipped": [row["id"] for row in rows if row not in cases],
        "systems": {},
    }
    semaphore = asyncio.Semaphore(jobs)

    async def run_one(row: dict, *, fixed: bool) -> dict:
        async with semaphore:
            return await _run_case(row, settings, live=llm, fixed=fixed)

    for system in ("fixed_serial", "adaptive"):
        results = await asyncio.gather(
            *(run_one(row, fixed=(system == "fixed_serial")) for row in cases)
        )
        groups: dict[str, list[dict]] = defaultdict(list)
        for result in results:
            groups[result["group"]].append(result)
        report["systems"][system] = {
            "details": results,
            "groups": {
                group: {
                    "n": len(group_rows),
                    "passed": sum(r["passed"] for r in group_rows),
                    "checks": {
                        check: sum(r["checks"][check] for r in group_rows) / len(group_rows)
                        for check in group_rows[0]["checks"]
                    },
                    "p50_ms": round(percentile([r["latency_ms"] for r in group_rows], 50), 1),
                    "p95_ms": round(percentile([r["latency_ms"] for r in group_rows], 95), 1),
                    "mean_model_calls": round(
                        sum(r["model_calls"] for r in group_rows) / len(group_rows), 2
                    ),
                }
                for group, group_rows in groups.items()
            },
        }
        if system == "adaptive":
            route_matrix: dict[str, dict[str, int]] = {}
            for result in results:
                expected_route = result["expected"]["route"]
                actual_route = result["actual"].get("route", "unrouted")
                counts = route_matrix.setdefault(expected_route, {})
                counts[actual_route] = counts.get(actual_route, 0) + 1
            report["route_selection"] = {
                "n": len(results),
                "correct": sum(result["checks"]["route"] for result in results),
                "unrouted": sum("route" not in result["actual"] for result in results),
                "expected_to_actual": route_matrix,
            }
    return report
