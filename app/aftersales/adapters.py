"""Connect the aftersales agents to the existing orders and RAG infrastructure."""

from datetime import UTC, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.aftersales.schemas import (
    AftersaleGoal,
    GoalAction,
    GoalPreview,
    OrderFacts,
    OrderLineFacts,
    PolicyDecision,
    PolicyEvidence,
    ReturnKind,
)
from app.core.enums import OrderStatus
from app.core.exceptions import DatabaseError, RetrievalError
from app.core.retry import with_exponential_backoff
from app.core.time import utcnow
from app.repositories.models import AftersaleLineRow, OrderItemRow
from app.repositories.order_repository import OrderRepository
from app.retrieval.self_rag import SelfRAGLoop
from app.schemas.retrieval import Citation

_POLICY_TOPICS = {
    GoalAction.RETURN: "退货资格、签收时效、质量问题及凭证、部分退款和优惠分摊",
    GoalAction.CANCEL: "订单商品未发货时的单独取消、部分退款和优惠分摊",
}
_SHOP_TIMEZONE = timezone(timedelta(hours=8))
_RETURN_REASONS = {
    "质量问题": ReturnKind.QUALITY,
    "质量问题退货": ReturnKind.QUALITY,
    "无理由": ReturnKind.NO_REASON,
    "七天无理由": ReturnKind.NO_REASON,
    "7天无理由": ReturnKind.NO_REASON,
}


class RepositoryOrderAgent:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def load(self, order_id: str, *, user_id: str) -> OrderFacts:
        async def read() -> OrderFacts:
            async with self._session_factory() as session:
                order, _ = await load_order_facts(session, order_id, user_id=user_id)
                return order

        return await with_exponential_backoff(read, operation_name="aftersales_load_order")


async def load_order_facts(
    session: AsyncSession, order_id: str, *, user_id: str, lock: bool = False
) -> tuple[OrderFacts, dict[int, AftersaleLineRow]]:
    order = await OrderRepository(session).get_visible_order_row(order_id, user_id, lock=lock)
    statement = (
        select(AftersaleLineRow)
        .join(OrderItemRow, OrderItemRow.id == AftersaleLineRow.item_id)
        .where(OrderItemRow.order_id == order_id)
        .order_by(AftersaleLineRow.item_id)
    )
    if lock:
        statement = statement.with_for_update(of=AftersaleLineRow)
    try:
        details = {line.item_id: line for line in await session.scalars(statement)}
    except SQLAlchemyError as exc:
        raise DatabaseError("failed to load item-level order facts") from exc
    single_line = len(order.items) == 1
    lines = []
    for item in sorted(order.items, key=lambda item: item.id):
        data = details.get(item.id)
        status = data.fulfillment_status if data else order.status if single_line else None
        lines.append(
            OrderLineFacts(
                line_id=item.sku,
                item_id=item.id,
                sku=item.sku,
                name=item.name,
                quantity=item.quantity,
                unit_price_cents=item.unit_price_cents,
                customized=item.customized,
                fulfillment_status=OrderStatus(status) if status else None,
                delivered_at=data.delivered_at
                if data
                else order.delivered_at
                if single_line
                else None,
                tracking_no=data.tracking_no
                if data
                else order.tracking_no
                if single_line
                else None,
                paid_cents=data.paid_cents if data else None,
                discount_cents=data.discount_cents if data else None,
                refunded_cents=data.refunded_cents if data else None,
            )
        )
    return (
        OrderFacts(
            order_id=order_id,
            status=OrderStatus(order.status),
            paid_at=order.paid_at,
            delivered_at=order.delivered_at,
            tracking_no=order.tracking_no,
            lines=lines,
        ),
        details,
    )


class RagPolicyAgent:
    def __init__(self, retrieval: SelfRAGLoop, *, top_k: int) -> None:
        self._retrieval = retrieval
        self._top_k = top_k

    async def search(self, goal: AftersaleGoal, line: OrderLineFacts) -> list[PolicyEvidence]:
        topic = _POLICY_TOPICS[goal.action]
        product_type = "定制商品" if line.customized else "普通商品"
        query = f"{topic}。商品：{line.name}（{product_type}）。"
        if goal.reason:
            query += f"申请原因：{goal.reason}。"
        return await self._search(query)

    async def _search(self, query: str) -> list[PolicyEvidence]:
        chunks = await with_exponential_backoff(
            lambda: self._retrieval.retrieve(query, top_k=self._top_k),
            operation_name="aftersales_policy_search",
        )
        return [
            PolicyEvidence(
                citation=Citation(
                    document_id=chunk.document_id,
                    title=chunk.title,
                    chunk_id=chunk.chunk_id,
                    section=chunk.section,
                ),
                policy_version=chunk.policy_version,
                excerpt=chunk.content,
            )
            for chunk in chunks
        ]

    async def assess(
        self, goal_index: int, goal: AftersaleGoal, line: OrderLineFacts
    ) -> GoalPreview:
        preview = GoalPreview(
            goal_index=goal_index, goal=goal, line=line, status="evidence_missing"
        )
        kind = goal.return_kind or _RETURN_REASONS.get((goal.reason or "").strip())
        if goal.action == GoalAction.CANCEL:
            target = ("aftersale_combined", "商品级取消")
            query = "订单包含多个商品时，可单独取消尚未发货的商品。"
        elif kind == ReturnKind.QUALITY:
            target = ("return_policy", "质量问题")
            query = "质量问题需在签收后 15 日内提交凭证。"
        elif line.customized and kind == ReturnKind.NO_REASON:
            target = ("return_policy", "定制商品")
            query = "印字、刻字、定做尺寸等定制商品不适用 7 天无理由。"
        else:
            target = ("return_policy", "7 天无理由退货")
            query = "签收次日起 7 个自然日内可申请无理由退货，商品需要不影响二次销售。"

        try:
            preview.evidence = await self.search(goal, line)
        except RetrievalError:
            preview.status = "retrieval_failed"
            preview.decision = PolicyDecision(
                goal_index=goal_index, status="missing_evidence", explanation="政策检索暂时不可用。"
            )
            return preview
        if goal.action == GoalAction.RETURN and kind is None:
            if preview.evidence:
                preview.status = "evidence_found"
            preview.decision = PolicyDecision(
                goal_index=goal_index,
                status="missing_information",
                explanation="这件商品是因为质量问题退货，还是申请无理由退货？",
                missing_fields=["return_kind"],
            )
            return preview

        def matches(evidence: PolicyEvidence) -> bool:
            return (evidence.citation.title, evidence.citation.section) == target

        applicable = next((evidence for evidence in preview.evidence if matches(evidence)), None)
        if applicable is None:
            try:
                applicable = next(
                    (evidence for evidence in await self._search(query) if matches(evidence)), None
                )
            except RetrievalError:
                preview.status = "retrieval_failed"
            if applicable is not None:
                preview.evidence.append(applicable)
        if applicable is None:
            preview.decision = PolicyDecision(
                goal_index=goal_index,
                status="missing_evidence",
                explanation="未检索到支持这项资格判断的政策条款。",
            )
            return preview

        preview.status = "evidence_found"
        decision = self.assess_facts(goal_index, goal, line)
        decision.citations = [applicable.citation]
        preview.decision = decision
        return preview

    @classmethod
    def assess_facts(cls, index: int, goal: AftersaleGoal, line: OrderLineFacts) -> PolicyDecision:
        """Reapply the qualification rules to fresh facts without another RAG call."""
        if goal.action == GoalAction.CANCEL:
            return cls._assess_cancellation(index, line)
        kind = goal.return_kind or _RETURN_REASONS.get((goal.reason or "").strip())
        return cls._assess_return(index, goal, line, kind)

    @staticmethod
    def _assess_cancellation(index: int, line: OrderLineFacts) -> PolicyDecision:
        status = line.fulfillment_status
        if status is None:
            return PolicyDecision(
                goal_index=index,
                status="missing_information",
                explanation="需要核实这件商品是否已发货。",
                missing_fields=["fulfillment_status"],
            )
        if status in {OrderStatus.CREATED, OrderStatus.PAID}:
            return PolicyDecision(
                goal_index=index,
                status="eligible",
                explanation="该商品尚未发货，可以申请单独取消。",
            )
        return PolicyDecision(
            goal_index=index,
            status="ineligible",
            explanation=f"该商品当前状态为 {status.value}，超出未发货商品单独取消的范围。",
        )

    @staticmethod
    def _assess_return(
        index: int, goal: AftersaleGoal, line: OrderLineFacts, kind: ReturnKind | None
    ) -> PolicyDecision:
        if line.fulfillment_status in {
            OrderStatus.CANCELLED,
            OrderStatus.REFUNDING,
            OrderStatus.REFUNDED,
        }:
            return PolicyDecision(
                goal_index=index, status="ineligible", explanation="该商品已经取消或进入售后。"
            )
        if line.customized and kind == ReturnKind.NO_REASON:
            return PolicyDecision(
                goal_index=index, status="ineligible", explanation="定制商品不适用无理由退货。"
            )
        if line.delivered_at is None:
            return PolicyDecision(
                goal_index=index,
                status="missing_information",
                explanation="需要核实这件商品的签收日期。",
                missing_fields=["delivered_at"],
            )
        delivered = line.delivered_at
        if delivered.tzinfo is None:
            delivered = delivered.replace(tzinfo=UTC)
        days = (
            utcnow().astimezone(_SHOP_TIMEZONE).date() - delivered.astimezone(_SHOP_TIMEZONE).date()
        ).days
        limit = 15 if kind == ReturnKind.QUALITY else 7
        if days > limit:
            return PolicyDecision(
                goal_index=index,
                status="ineligible",
                explanation=f"已超过签收后 {limit} 日的申请期限。",
            )
        if kind == ReturnKind.QUALITY:
            if not (goal.proof_reference or "").strip():
                return PolicyDecision(
                    goal_index=index,
                    status="missing_information",
                    explanation="请提供这件商品质量问题的凭证编号。",
                    missing_fields=["proof_reference"],
                )
            return PolicyDecision(
                goal_index=index,
                status="eligible",
                explanation="仍在质量退货时效内，可以提交申请，凭证需由售后审核。",
            )
        if goal.resalable is None:
            return PolicyDecision(
                goal_index=index,
                status="missing_information",
                explanation="请确认商品的拆封、激活或使用情况是否影响二次销售。",
                missing_fields=["resalable"],
            )
        if not goal.resalable:
            return PolicyDecision(
                goal_index=index,
                status="ineligible",
                explanation="影响二次销售的商品不适用无理由退货。",
            )
        return PolicyDecision(
            goal_index=index, status="eligible", explanation="符合通用无理由退货申请条件。"
        )
