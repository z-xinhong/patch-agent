import json
from datetime import timedelta
from unittest.mock import AsyncMock

import pytest

from app.aftersales.adapters import RagPolicyAgent
from app.aftersales.planning import CoordinatorAgent
from app.aftersales.schemas import (
    OrderFacts,
    OrderLineFacts,
    PreviewRequest,
)
from app.aftersales.service import AftersalePreviewService
from app.core.enums import OrderStatus
from app.core.exceptions import InvalidRequestError
from app.core.time import utcnow
from app.providers.base import LLMProvider, LLMResponse
from app.providers.fake import FakeLLMProvider
from app.retrieval.self_rag import SelfRAGLoop
from app.schemas.retrieval import RetrievedChunk

CONDITIONAL_QUERY = "耳机有质量问题，只有能申请退货才帮我检查能否取消保护套"
GOALS = [
    {"action": "return", "line_id": "headset", "return_kind": "quality"},
    {"action": "cancel", "line_id": "case"},
]
DEPENDENCY = {"prerequisite": 0, "dependent": 1}


@pytest.fixture
def order() -> OrderFacts:
    return OrderFacts(
        order_id="A",
        status=OrderStatus.SHIPPED,
        lines=[
            OrderLineFacts(
                line_id="headset",
                name="耳机",
                sku="H",
                quantity=1,
                unit_price_cents=1000,
                fulfillment_status=OrderStatus.DELIVERED,
                delivered_at=utcnow() - timedelta(days=1),
            ),
            OrderLineFacts(
                line_id="case",
                name="保护套",
                sku="C",
                quantity=1,
                unit_price_cents=200,
                fulfillment_status=OrderStatus.PAID,
            ),
        ],
    )


@pytest.mark.parametrize("conditional", [False, True])
async def test_natural_language_workflow_with_model_dependencies(
    conditional: bool, order: OrderFacts
) -> None:
    """An unresolved return blocks only a cancellation that depends on it."""
    model = FakeLLMProvider(
        {
            '"lines"': json.dumps(
                {"goals": GOALS, "dependencies": [DEPENDENCY] if conditional else []}
            ),
        }
    )
    order_agent = AsyncMock()
    order_agent.load.return_value = order
    retrieval = AsyncMock(spec=SelfRAGLoop)
    retrieval.retrieve.return_value = [
        RetrievedChunk(
            document_id="returns",
            title="return_policy",
            chunk_id="returns_quality",
            section="质量问题",
            content="质量问题需在签收后 15 日内提交凭证。",
            score=1,
        ),
        RetrievedChunk(
            document_id="combined",
            title="aftersale_combined",
            chunk_id="combined_cancel",
            section="商品级取消",
            content="可单独取消尚未发货的商品。",
            score=1,
        ),
    ]
    policy = RagPolicyAgent(retrieval, top_k=4)
    service = AftersalePreviewService(CoordinatorAgent(model), order_agent, policy)
    message = "耳机有质量问题想退，保护套也想取消"
    if conditional:
        message = CONDITIONAL_QUERY
    result = await service.preview(PreviewRequest(order_id="A", user_id="owner", message=message))

    order_agent.load.assert_awaited_once_with("A", user_id="owner")
    assert result.plan.source == "model"
    assert len(model.calls) == 1
    assert result.follow_ups[0].fields == ["proof_reference"]
    first, second = result.goals
    assert first.decision is not None
    assert first.decision.citations[0].chunk_id == "returns_quality"
    if conditional:
        assert second.status == "blocked"
        assert second.blocked_by == [0]
    else:
        assert second.decision is not None
        assert second.decision.status == "eligible"
        assert second.decision.citations[0].chunk_id == "combined_cancel"
    assert retrieval.retrieve.await_count == (1 if conditional else 2)


@pytest.mark.parametrize(
    "bad_output",
    [
        "我先核查能不能退耳机。",
        json.dumps({"goals": GOALS[:1], "dependencies": []}),
        json.dumps({"goals": GOALS, "dependencies": []}),
        json.dumps({"goals": GOALS, "dependencies": [{"prerequisite": 1, "dependent": 0}]}),
        json.dumps(
            {
                "goals": GOALS,
                "dependencies": [DEPENDENCY, {"prerequisite": 1, "dependent": 0}],
            }
        ),
        json.dumps(
            {"goals": [GOALS[0], {**GOALS[1], "line_id": "other"}], "dependencies": [DEPENDENCY]}
        ),
    ],
    ids=["invalid-json", "missing-goal", "missing-edge", "reversed", "cyclic", "wrong-order"],
)
async def test_interpretation_repairs_incomplete_condition(
    bad_output: str, order: OrderFacts
) -> None:
    model = AsyncMock(spec=LLMProvider)
    model.generate.side_effect = [
        LLMResponse(bad_output),
        LLMResponse(json.dumps({"goals": GOALS, "dependencies": [DEPENDENCY]})),
    ]
    coordinator = CoordinatorAgent(model)
    request = PreviewRequest(order_id="A", user_id="owner", message=CONDITIONAL_QUERY)
    resolved = await coordinator.resolve_goals(request, order)
    plan = await coordinator.plan(resolved.goals, dependencies=resolved.dependencies)
    assert model.generate.await_count == 2
    assert "feedback" in json.loads(model.generate.await_args_list[1].args[0][1]["content"])
    assert plan.route.value == "dag"
    assert plan.nodes[2].depends_on == ("order", "check-1")


async def test_unrepaired_condition_requests_clarification_before_policy_calls(
    order: OrderFacts,
) -> None:
    model = AsyncMock(spec=LLMProvider)
    model.generate.return_value = LLMResponse(json.dumps({"goals": GOALS[:1], "dependencies": []}))
    order_agent = AsyncMock()
    order_agent.load.return_value = order
    policy = AsyncMock()
    service = AftersalePreviewService(CoordinatorAgent(model), order_agent, policy)
    with pytest.raises(InvalidRequestError, match="请确认条件的两端"):
        await service.preview(
            PreviewRequest(order_id="A", user_id="owner", message=CONDITIONAL_QUERY)
        )
    assert model.generate.await_count == 2
    policy.assess.assert_not_awaited()


async def test_condition_on_shipping_is_a_single_cancel_goal(order: OrderFacts) -> None:
    model = FakeLLMProvider({'"lines"': json.dumps({"goals": GOALS[1:], "dependencies": []})})
    coordinator = CoordinatorAgent(model)
    resolved = await coordinator.resolve_goals(
        PreviewRequest(order_id="A", user_id="owner", message="如果保护套还没发货就取消保护套"),
        order,
    )
    plan = await coordinator.plan(resolved.goals, dependencies=resolved.dependencies)
    assert plan.route.value == "template"
    assert len(model.calls) == 1
