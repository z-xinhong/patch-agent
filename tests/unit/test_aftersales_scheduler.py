import asyncio

import pytest

from app.aftersales.scheduler import run_task_plan
from app.aftersales.schemas import NodeKind, Route, TaskNode, TaskPlan


@pytest.mark.parametrize(
    ("dependencies", "message"),
    [(("missing",), "missing dependencies"), (("root",), "cycle")],
)
async def test_invalid_graph_is_rejected_before_execution(dependencies, message) -> None:
    plan = TaskPlan(
        route=Route.DAG,
        nodes=(TaskNode(id="root", kind=NodeKind.LOAD_ORDER, depends_on=dependencies),),
        result_node_id="root",
    )

    async def execute(node, inputs):
        pytest.fail(f"invalid plan started {node.id}")

    with pytest.raises(ValueError, match=message):
        await run_task_plan(plan, execute)


async def test_task_starts_when_its_own_dependencies_finish() -> None:
    plan = TaskPlan(
        route=Route.DAG,
        nodes=(
            TaskNode(id="order", kind=NodeKind.LOAD_ORDER),
            TaskNode(id="return", kind=NodeKind.CHECK_GOALS, depends_on=("order",)),
            TaskNode(id="cancel", kind=NodeKind.CHECK_GOALS, depends_on=("order",)),
            TaskNode(id="review", kind=NodeKind.COLLECT, depends_on=("return",)),
            TaskNode(id="result", kind=NodeKind.COLLECT, depends_on=("review", "cancel")),
        ),
        result_node_id="result",
    )
    reviewed = asyncio.Event()

    async def execute(node, inputs):
        assert inputs == {parent: parent for parent in node.depends_on}
        if node.id == "cancel":
            await reviewed.wait()
        if node.id == "review":
            reviewed.set()
        return node.id

    results = await asyncio.wait_for(run_task_plan(plan, execute), timeout=2)
    assert results == {node.id: node.id for node in plan.nodes}
