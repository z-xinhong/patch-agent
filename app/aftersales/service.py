"""Dispatch the direct, template and DAG aftersales paths."""

import logging
from collections.abc import Callable, Mapping, Sequence

from app.aftersales.ports import Coordinator, OrderAgent, PolicyAgent
from app.aftersales.scheduler import run_task_plan
from app.aftersales.schemas import (
    INTERPRETATION_VERSION,
    AftersaleGoal,
    GoalAction,
    GoalPreview,
    NodeKind,
    NodeProgress,
    OrderFacts,
    OrderLineFacts,
    PreviewRequest,
    PreviewResponse,
    Route,
    TaskNode,
    TaskPlan,
)
from app.core.exceptions import InvalidRequestError

GoalResults = tuple[GoalPreview, ...]
ProgressObserver = Callable[[NodeProgress], None]
logger = logging.getLogger(__name__)


def needs_retry(goal: GoalPreview) -> bool:
    return goal.status in {"failed", "retrieval_failed"} or (
        goal.decision is not None and goal.decision.status == "missing_evidence"
    )


def goal_progress(node_id: str, goals: Sequence[GoalPreview]) -> NodeProgress:
    if any(needs_retry(goal) for goal in goals):
        return NodeProgress(node_id=node_id, state="failed")
    if any(goal.status == "blocked" for goal in goals):
        return NodeProgress(node_id=node_id, state="blocked")
    if any(goal.decision and goal.decision.status == "missing_information" for goal in goals):
        return NodeProgress(node_id=node_id, state="waiting_information")
    return NodeProgress(node_id=node_id, state="completed")


class AftersalePreviewService:
    def __init__(
        self, coordinator: Coordinator, order_agent: OrderAgent, policy_agent: PolicyAgent
    ) -> None:
        self._coordinator = coordinator
        self._order_agent = order_agent
        self._policy_agent = policy_agent

    async def preview(
        self, request: PreviewRequest, observer: ProgressObserver | None = None
    ) -> PreviewResponse:
        order = await self._load_order(request.order_id, request.user_id, observer)
        resolved = await self._coordinator.resolve_goals(request, order)
        lines = self._select_lines(resolved.goals, order)
        plan = await self._coordinator.plan(resolved.goals, dependencies=resolved.dependencies)
        return await self._execute(order, plan, resolved.goals, lines, {}, observer)

    async def _load_order(
        self, order_id: str, user_id: str, observer: ProgressObserver | None
    ) -> OrderFacts:
        if observer:
            observer(NodeProgress(node_id="order", state="running"))
        try:
            order = await self._order_agent.load(order_id, user_id=user_id)
        except Exception:
            if observer:
                observer(NodeProgress(node_id="order", state="failed"))
            raise
        if observer:
            observer(NodeProgress(node_id="order", state="completed"))
        return order

    async def resume(
        self,
        previous: PreviewResponse,
        user_id: str,
        goals: list[AftersaleGoal],
        *,
        message: str | None,
        refresh_time_rules: bool,
        observer: ProgressObserver | None = None,
    ) -> PreviewResponse:
        order = await self._load_order(previous.order.order_id, user_id, observer)
        if message is not None and previous.plan.interpretation_version != INTERPRETATION_VERSION:
            resolved = await self._coordinator.resolve_goals(
                PreviewRequest(order_id=order.order_id, user_id=user_id, message=message), order
            )
            prior_by_goal = {(goal.action, goal.line_id): goal for goal in goals}
            refreshed = []
            for goal in resolved.goals:
                prior_goal = prior_by_goal.get((goal.action, goal.line_id))
                if prior_goal is not None:
                    goal = goal.model_copy(
                        update={
                            "return_kind": goal.return_kind or prior_goal.return_kind,
                            "proof_reference": prior_goal.proof_reference,
                            "resalable": prior_goal.resalable,
                        }
                    )
                refreshed.append(goal)
            plan = await self._coordinator.plan(refreshed, dependencies=resolved.dependencies)
            return await self._execute(
                order, plan, refreshed, self._select_lines(refreshed, order), {}, observer
            )
        lines = self._select_lines(goals, order)
        plan = previous.plan
        if plan.source == "fallback":
            plan = await self._coordinator.plan(goals)
        dirty: set[int] = set()
        if plan != previous.plan:
            dirty.update(range(len(goals)))
        for prior, (goal, line) in zip(previous.goals, zip(goals, lines, strict=True), strict=True):
            if (
                prior.goal != goal
                or prior.line != line
                or prior.status in {"failed", "retrieval_failed", "evidence_missing"}
                or (refresh_time_rules and goal.action == GoalAction.RETURN)
            ):
                dirty.add(prior.goal_index)
        affected_nodes = {node.id for node in plan.nodes if dirty.intersection(node.goal_indices)}
        while True:
            downstream = {
                node.id for node in plan.nodes if affected_nodes.intersection(node.depends_on)
            }
            if downstream <= affected_nodes:
                break
            affected_nodes.update(downstream)
        for node in plan.nodes:
            if node.id in affected_nodes and plan.route == Route.DAG:
                dirty.update(node.goal_indices)
        cached = {
            prior.goal_index: prior for prior in previous.goals if prior.goal_index not in dirty
        }
        return await self._execute(order, plan, goals, lines, cached, observer)

    async def _execute(
        self,
        order: OrderFacts,
        plan: TaskPlan,
        goals: list[AftersaleGoal],
        lines: list[OrderLineFacts],
        cached: Mapping[int, GoalPreview],
        observer: ProgressObserver | None,
    ) -> PreviewResponse:
        if observer and plan.route != Route.DAG:
            observer(NodeProgress(node_id=plan.result_node_id, state="running"))
        match plan.route:
            case Route.DIRECT:
                previews = tuple(
                    GoalPreview(goal_index=index, goal=goal, line=line, status="facts_loaded")
                    for index, (goal, line) in enumerate(zip(goals, lines, strict=True))
                )
            case Route.TEMPLATE:
                results = []
                for index, (goal, line) in enumerate(zip(goals, lines, strict=True)):
                    results.append(cached.get(index) or await self._check_goal(index, goal, line))
                previews = tuple(results)
            case Route.DAG:
                previews = await self._run_dag(plan, goals, lines, cached, observer)
        if observer:
            observer(goal_progress(plan.result_node_id, previews))

        if sorted(preview.goal_index for preview in previews) != list(range(len(goals))):
            raise ValueError("aftersales plan must cover each goal exactly once")
        return self._coordinator.summarize(order, plan, previews)

    async def _run_dag(
        self,
        plan: TaskPlan,
        goals: list[AftersaleGoal],
        lines: list[OrderLineFacts],
        cached: Mapping[int, GoalPreview],
        observer: ProgressObserver | None,
    ) -> GoalResults:
        async def execute(node: TaskNode, inputs: Mapping[str, GoalResults]) -> GoalResults:
            match node.kind:
                case NodeKind.LOAD_ORDER:
                    # The order snapshot was already loaded for goal resolution and is shared.
                    return ()
                case NodeKind.CHECK_GOALS:
                    (index,) = node.goal_indices
                    blocked_by = sorted(
                        prerequisite.goal_index
                        for batch in inputs.values()
                        for prerequisite in batch
                        if prerequisite.decision is None
                        or prerequisite.decision.status != "eligible"
                    )
                    if blocked_by:
                        if observer:
                            observer(NodeProgress(node_id=node.id, state="blocked"))
                        return (
                            GoalPreview(
                                goal_index=index,
                                goal=goals[index],
                                line=lines[index],
                                status="blocked",
                                blocked_by=blocked_by,
                            ),
                        )
                    if observer and index not in cached:
                        observer(NodeProgress(node_id=node.id, state="running"))
                    result = cached.get(index) or await self._check_goal(
                        index, goals[index], lines[index]
                    )
                    if observer:
                        observer(goal_progress(node.id, (result,)))
                    return (result,)
                case NodeKind.COLLECT:
                    if observer:
                        observer(NodeProgress(node_id=node.id, state="running"))
                    return tuple(preview for batch in inputs.values() for preview in batch)

        results = await run_task_plan(plan, execute)
        return results[plan.result_node_id]

    @staticmethod
    def _select_lines(goals: list[AftersaleGoal], order: OrderFacts) -> list[OrderLineFacts]:
        selected = []
        for goal in goals:
            matches = [line for line in order.lines if line.line_id == goal.line_id]
            if len(matches) != 1:
                raise InvalidRequestError(f"order line missing or ambiguous: {goal.line_id}")
            selected.append(matches[0])
        return selected

    async def _check_goal(
        self, index: int, goal: AftersaleGoal, line: OrderLineFacts
    ) -> GoalPreview:
        if goal.action == GoalAction.TRACK:
            return GoalPreview(goal_index=index, goal=goal, line=line, status="facts_loaded")
        try:
            return await self._policy_agent.assess(index, goal, line)
        except Exception:
            logger.exception("aftersales_policy_node_failed", extra={"goal_index": index})
            return GoalPreview(goal_index=index, goal=goal, line=line, status="failed")
