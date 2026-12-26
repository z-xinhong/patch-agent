"""Service boundaries for the aftersales workflow."""

from typing import Protocol

from app.aftersales.schemas import (
    AftersaleGoal,
    GoalDependency,
    GoalPreview,
    OrderFacts,
    OrderLineFacts,
    PreviewRequest,
    PreviewResponse,
    ResolvedGoals,
    TaskPlan,
)


class Coordinator(Protocol):
    async def resolve_goals(self, request: PreviewRequest, order: OrderFacts) -> ResolvedGoals: ...

    async def plan(
        self, goals: list[AftersaleGoal], *, dependencies: tuple[GoalDependency, ...] | None = None
    ) -> TaskPlan: ...

    def summarize(
        self, order: OrderFacts, plan: TaskPlan, previews: tuple[GoalPreview, ...]
    ) -> PreviewResponse: ...


class OrderAgent(Protocol):
    async def load(self, order_id: str, *, user_id: str) -> OrderFacts: ...


class PolicyAgent(Protocol):
    async def assess(
        self, goal_index: int, goal: AftersaleGoal, line: OrderLineFacts
    ) -> GoalPreview: ...
