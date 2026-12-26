"""Durable aftersales checkpoints and atomic simulated-store submission."""

from datetime import timedelta
from typing import Literal

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.aftersales.adapters import RagPolicyAgent, load_order_facts
from app.aftersales.money import quote_refund
from app.aftersales.schemas import (
    INTERPRETATION_VERSION,
    AftersaleGoal,
    ExecutedLine,
    ExecutionReceipt,
    GoalAction,
    NodeKind,
    NodeProgress,
    PreviewRequest,
    PreviewResponse,
    ResumeWorkflow,
    WorkflowRevision,
    WorkflowSnapshot,
    WorkflowState,
)
from app.aftersales.service import (
    AftersalePreviewService,
    ProgressObserver,
    goal_progress,
    needs_retry,
)
from app.core.enums import OrderStatus
from app.core.error_codes import ErrorCode
from app.core.exceptions import AppError, DatabaseError, InvalidRequestError
from app.core.ids import new_id
from app.core.time import utcnow
from app.repositories.models import AftersaleCaseRow, AftersaleWorkflowRow, AuditLogRow


def _conflict(message: str) -> AppError:
    return AppError(message, error_code=ErrorCode.IDEMPOTENCY_CONFLICT, http_status=409)


def _requires_reinterpretation(snapshot: WorkflowSnapshot, original_message: str | None) -> bool:
    return (
        original_message is not None
        and snapshot.preview.plan.interpretation_version != INTERPRETATION_VERSION
    )


def _snapshot(
    workflow_id: str,
    revision: int,
    preview: PreviewResponse,
    *,
    chat_session_id: str | None = None,
) -> WorkflowSnapshot:
    progress: list[NodeProgress] = []
    for node in preview.plan.nodes:
        goals = [preview.goals[index] for index in node.goal_indices]
        progress.append(
            goal_progress(node.id, preview.goals if node.kind == NodeKind.COLLECT else goals)
        )

    result = WorkflowSnapshot(
        workflow_id=workflow_id,
        revision=revision,
        chat_session_id=chat_session_id,
        status=WorkflowState.COMPLETE,
        updated_at=utcnow(),
        preview=preview,
        progress=progress,
    )
    if preview.plan.source == "fallback" or any(needs_retry(goal) for goal in preview.goals):
        result.status = WorkflowState.NEEDS_RETRY
        result.message = "部分任务失败，请重试。已完成的独立分支会保留。"
    elif preview.follow_ups:
        result.status = WorkflowState.NEEDS_INPUT
    else:
        try:
            quote = quote_refund(preview.goals)
        except ValueError as exc:
            result.status = WorkflowState.NEEDS_REVIEW
            result.message = str(exc)
        else:
            if quote.lines:
                result.status = WorkflowState.READY
                result.quote = quote
    return result


class AftersaleWorkflowService:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        preview_service: AftersalePreviewService,
    ) -> None:
        self._sessions = session_factory
        self._preview = preview_service

    async def start(
        self,
        request: PreviewRequest,
        observer: ProgressObserver | None = None,
        *,
        chat_session_id: str | None = None,
    ) -> WorkflowSnapshot:
        preview = await self._preview.preview(request, observer)
        result = _snapshot(new_id("wf_")[:32], 1, preview, chat_session_id=chat_session_id)
        async with self._sessions.begin() as session:
            session.add(
                AftersaleWorkflowRow(
                    workflow_id=result.workflow_id,
                    order_id=request.order_id,
                    user_id=request.user_id,
                    revision=result.revision,
                    message=request.message,
                    snapshot=result.model_dump_json(),
                    updated_at=result.updated_at,
                )
            )
        return result

    async def _load(self, workflow_id: str, user_id: str) -> tuple[WorkflowSnapshot, str | None]:
        async with self._sessions() as session:
            row = await session.scalar(
                select(AftersaleWorkflowRow).where(
                    AftersaleWorkflowRow.workflow_id == workflow_id,
                    AftersaleWorkflowRow.user_id == user_id,
                )
            )
            if row is None:
                raise AppError(
                    "售后任务不存在。", error_code=ErrorCode.INVALID_REQUEST, http_status=404
                )
            return WorkflowSnapshot.model_validate_json(row.snapshot), row.message

    async def get(
        self, workflow_id: str, user_id: str, *, chat_session_id: str | None = None
    ) -> WorkflowSnapshot:
        snapshot, message = await self._load(workflow_id, user_id)
        if chat_session_id is not None and snapshot.chat_session_id != chat_session_id:
            raise InvalidRequestError("当前会话中找不到该售后任务。")
        if snapshot.status == WorkflowState.READY and _requires_reinterpretation(snapshot, message):
            return snapshot.model_copy(
                update={
                    "status": WorkflowState.NEEDS_RETRY,
                    "quote": None,
                    "message": "请重新核查原始诉求后生成报价。",
                }
            )
        return snapshot

    async def resume(
        self, workflow_id: str, request: ResumeWorkflow, observer: ProgressObserver | None = None
    ) -> WorkflowSnapshot:
        previous, message = await self._load(workflow_id, request.user_id)
        if previous.revision != request.revision or previous.receipt is not None:
            raise _conflict("任务已更新或已提交，请刷新后查看。")
        goals = self._apply_inputs(previous, request)
        shop_offset = timedelta(hours=8)
        preview = await self._preview.resume(
            previous.preview,
            request.user_id,
            goals,
            message=message,
            refresh_time_rules=(
                (previous.updated_at + shop_offset).date() != (utcnow() + shop_offset).date()
            ),
            observer=observer,
        )
        result = _snapshot(
            workflow_id, previous.revision + 1, preview, chat_session_id=previous.chat_session_id
        )
        async with self._sessions.begin() as session:
            if not await self._claim_revision(session, workflow_id, request):
                raise _conflict("任务已更新，请刷新后继续。")
            await self._save(session, result)
        return result

    @staticmethod
    def _apply_inputs(previous: WorkflowSnapshot, request: ResumeWorkflow) -> list[AftersaleGoal]:
        goals = [preview.goal for preview in previous.preview.goals]
        requested = {
            follow_up.goal_index: set(follow_up.fields) for follow_up in previous.preview.follow_ups
        }
        seen: set[int] = set()
        for entry in request.inputs:
            fields = entry.model_dump(exclude={"goal_index"}, exclude_none=True)
            if (
                entry.goal_index in seen
                or not fields
                or fields.keys() - requested.get(entry.goal_index, set())
            ):
                raise InvalidRequestError("只能填写当前任务明确要求补充的字段。")
            seen.add(entry.goal_index)
            goals[entry.goal_index] = goals[entry.goal_index].model_copy(update=fields)
        return goals

    async def confirm(self, workflow_id: str, request: WorkflowRevision) -> WorkflowSnapshot:
        previous, message = await self._load(workflow_id, request.user_id)
        if previous.receipt is not None and previous.revision == request.revision + 1:
            return previous
        if previous.revision != request.revision or previous.status != WorkflowState.READY:
            raise _conflict("当前版本没有可提交的报价，请刷新任务。")
        if _requires_reinterpretation(previous, message):
            raise _conflict("这份报价需要重新核查原始诉求，请重新核查后再确认。")
        try:
            async with self._sessions.begin() as session:
                if await self._claim_revision(session, workflow_id, request):
                    result = await self._submit(session, previous, request.user_id)
                    await self._save(session, result)
                    return result
        except IntegrityError as exc:
            raise _conflict("售后提交发生冲突，整份方案未提交。请刷新任务。") from exc
        except SQLAlchemyError as exc:
            raise DatabaseError("售后提交未完成，请刷新状态后重试。") from exc
        latest = await self.get(workflow_id, request.user_id)
        if latest.receipt is not None and latest.revision == request.revision + 1:
            return latest
        raise _conflict("任务已更新，请刷新后查看。")

    async def _submit(
        self, session: AsyncSession, snapshot: WorkflowSnapshot, user_id: str
    ) -> WorkflowSnapshot:
        order, details = await load_order_facts(
            session, snapshot.preview.order.order_id, user_id=user_id, lock=True
        )
        current = {line.item_id: line for line in order.lines}
        for goal in snapshot.preview.goals:
            if goal.goal.action == GoalAction.TRACK:
                continue
            fresh_line = current.get(goal.line.item_id)
            if fresh_line is None or fresh_line != goal.line:
                raise _conflict("商品状态或实付信息已变化，请刷新报价后再确认。")
            if goal.decision and goal.decision.status == "eligible":
                if (
                    RagPolicyAgent.assess_facts(goal.goal_index, goal.goal, fresh_line).status
                    != "eligible"
                ):
                    raise _conflict("售后资格已变化，请刷新报价后再确认。")
        quote = quote_refund(snapshot.preview.goals)
        if quote != snapshot.quote:
            raise _conflict("报价已变化，请重新确认。")
        items_by_line = {
            goal.line.line_id: goal.line.item_id
            for goal in snapshot.preview.goals
            if goal.decision is not None and goal.decision.status == "eligible"
        }
        items: list[ExecutedLine] = []
        for line in quote.lines:
            item_id = items_by_line[line.line_id]
            if item_id is None or item_id not in details:
                raise _conflict("商品实付明细不可用，请刷新报价。")
            data = details[item_id]
            case_id = new_id("as_")[:32]
            status: Literal["cancelled", "return_requested"]
            if line.action == "cancel":
                status = "cancelled"
                data.fulfillment_status = OrderStatus.CANCELLED.value
                data.refunded_cents += line.refund_cents
            else:
                status = "return_requested"
                data.fulfillment_status = OrderStatus.REFUNDING.value
            session.add(
                AftersaleCaseRow(
                    case_id=case_id,
                    item_id=item_id,
                    workflow_id=snapshot.workflow_id,
                    action=line.action,
                    status=status,
                    refund_cents=line.refund_cents,
                )
            )
            items.append(ExecutedLine(case_id=case_id, status=status, **line.model_dump()))
        session.add(
            AuditLogRow(
                trace_id=snapshot.workflow_id, action="confirm_aftersales", payload=order.order_id
            )
        )
        return snapshot.model_copy(
            update={
                "revision": snapshot.revision + 1,
                "status": WorkflowState.CONFIRMED,
                "updated_at": utcnow(),
                "receipt": ExecutionReceipt(
                    proposal_id=snapshot.workflow_id,
                    aftersale_ids=[item.case_id for item in items],
                    items=items,
                ),
            }
        )

    @staticmethod
    async def _claim_revision(
        session: AsyncSession, workflow_id: str, request: WorkflowRevision
    ) -> bool:
        updated = await session.scalar(
            update(AftersaleWorkflowRow)
            .where(
                AftersaleWorkflowRow.workflow_id == workflow_id,
                AftersaleWorkflowRow.user_id == request.user_id,
                AftersaleWorkflowRow.revision == request.revision,
            )
            .values(revision=request.revision + 1)
            .returning(AftersaleWorkflowRow.workflow_id)
        )
        return updated is not None

    @staticmethod
    async def _save(session: AsyncSession, snapshot: WorkflowSnapshot) -> None:
        await session.execute(
            update(AftersaleWorkflowRow)
            .where(AftersaleWorkflowRow.workflow_id == snapshot.workflow_id)
            .values(snapshot=snapshot.model_dump_json(), updated_at=snapshot.updated_at)
        )
