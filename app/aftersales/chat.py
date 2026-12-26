"""Route item-level requests and serve workflow turns through ordinary chat."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from app.aftersales.schemas import (
    GoalAction,
    GoalInput,
    PreviewRequest,
    ResumeWorkflow,
    ReturnKind,
    WorkflowRevision,
    WorkflowSnapshot,
    WorkflowState,
)
from app.aftersales.workflow import AftersaleWorkflowService
from app.core.enums import OrderStatus, ToolRisk
from app.core.error_codes import ErrorCode
from app.core.exceptions import AppError, InvalidRequestError, LLMProviderError
from app.schemas.chat import ActionProposal, ChatAftersale, ChatMessage
from app.schemas.retrieval import Citation

_ORDER_ID = re.compile(r"(?<![a-z0-9_])(?:ORD[-_]?\d{4,27}|\d{12,32})(?![a-z0-9_])", re.I)
_ITEM_SCOPE = re.compile(r"这(?:个|笔|张)?(?:订单|单)|本(?:订单|单)|订单(?:里|中)|我买的|我收到的")
_ACTION = re.compile(r"退货|(?:能|可|想|要|帮我|能不能|能否|可以)退(?!款|钱|回|差|运费)|取消|撤单")
_LOOKUP = re.compile(
    r"退货(?:进度|状态|地址|单号|申请(?:到哪|是否通过)|的?钱|后?退款进度)"
    r"|取消(?:退货|退款)(?:申请|单)?"
    r"|(?:是否|已经|有没有|已)取消|取消(?:成功|状态|进度|了吗|了没)"
)
_POLICY = re.compile(r"政策|规则|说明|流程|怎么退|退货地址")
_WHOLE_ORDER = re.compile(
    r"(?:(?:请|麻烦|帮我|我要|我想|帮忙|给我)\s*)*"
    r"(?:取消\s*(?:这(?:个|笔|张)?\s*)?(?:订单|单)?|(?:申请|提交)?\s*退货)"
    r"\s*(?:订单|的)?"
)
_CONDITIONAL = re.compile(
    r"(?:只有|如果|若|仅当).+?(?:才|就|再|则)|(?:之后|以后|通过后)[，,\s]*(?:才|再)"
)
_CHECK_REQUEST = re.compile(r"帮我|我要|我想|查|退货资格|取消资格")
_WORKFLOW_ID = r"wf_[0-9a-f]{29}"
_VERSIONED_ID = re.compile(rf"(?P<id>{_WORKFLOW_ID}):(?P<revision>[1-9][0-9]{{0,8}})")
_COMMANDS: dict[str, Literal["view", "retry", "supply", "confirm"]] = {
    "查看售后": "view",
    "重试售后": "retry",
    "补充售后": "supply",
    "确认售后": "confirm",
}
_INPUT = re.compile(r"([1-8])\s+(退货类型|凭证编号|可二次销售)\s*[=＝]\s*(.{1,256})")
_ASK_ORDER = "请发送这笔订单的订单号，例如 `ORD20001`，我会继续核查刚才的售后诉求。"
_COMMAND_HELP = (
    "请使用售后回复中的任务编号和版本。可以发送 `查看售后 任务编号`，"
    "或复制回复提供的补充、重试命令。"
)
_ORDER_STATUS = {
    OrderStatus.CREATED: "待支付",
    OrderStatus.PAID: "已支付，待发货",
    OrderStatus.SHIPPED: "已发货",
    OrderStatus.DELIVERED: "已签收",
    OrderStatus.CANCELLED: "已取消",
    OrderStatus.REFUNDING: "售后处理中",
    OrderStatus.REFUNDED: "已退款",
}
_ACTION_LABEL = {GoalAction.TRACK: "查物流", GoalAction.RETURN: "退货", GoalAction.CANCEL: "取消"}


@dataclass(frozen=True)
class AftersaleTurn:
    kind: Literal["start", "view", "retry", "supply", "confirm", "invalid"]
    text: str


def is_aftersale_confirmation(action_id: str | None) -> bool:
    return bool(action_id and action_id.startswith("wf_"))


def match_turn(
    query: str, history: list[ChatMessage], confirm_action_id: str | None
) -> AftersaleTurn | None:
    if confirm_action_id:
        if is_aftersale_confirmation(confirm_action_id):
            return AftersaleTurn("confirm", confirm_action_id)
        return None

    query = query.strip()
    parts = query.split(maxsplit=1)
    if parts and (kind := _COMMANDS.get(parts[0])):
        return AftersaleTurn(kind, parts[1]) if len(parts) == 2 else AftersaleTurn("invalid", query)
    if (
        len(history) >= 2
        and history[-1].role == "assistant"
        and history[-1].content == _ASK_ORDER
        and history[-2].role == "user"
        and _ORDER_ID.fullmatch(re.sub(r"^订单号\s*[:：]?\s*", "", query).rstrip("。"))
    ):
        return AftersaleTurn("start", f"{query}\n{history[-2].content}")

    actions = _ACTION.findall(_LOOKUP.sub("", query))
    if not actions:
        return None
    remainder = _ORDER_ID.sub(" ", query).strip(" 。！？!?,，")
    if _WHOLE_ORDER.fullmatch(remainder):
        return None
    if _ORDER_ID.search(query):
        return AftersaleTurn("start", query)
    if not _POLICY.search(query) and (
        _ITEM_SCOPE.search(query)
        or len(actions) >= 2
        and _CONDITIONAL.search(query)
        and _CHECK_REQUEST.search(query)
    ):
        return AftersaleTurn("start", query)
    return None


def _goal_input(text: str) -> GoalInput:
    match = _INPUT.fullmatch(text.strip())
    if not match:
        raise InvalidRequestError("请按回复中的格式补充，每次填写一项。")
    number, field, value = match.groups()
    value = value.strip()
    index = int(number) - 1
    if field == "凭证编号" and value:
        return GoalInput(goal_index=index, proof_reference=value)
    if field == "退货类型" and value in {"质量问题", "无理由"}:
        kind = ReturnKind.QUALITY if value == "质量问题" else ReturnKind.NO_REASON
        return GoalInput(goal_index=index, return_kind=kind)
    if field == "可二次销售" and value in {"是", "否"}:
        return GoalInput(goal_index=index, resalable=value == "是")
    raise InvalidRequestError("请填写有效的凭证编号、退货类型或二次销售情况。")


def _yuan(cents: int) -> str:
    return f"¥{cents // 100}.{cents % 100:02d}"


def _format_snapshot(snapshot: WorkflowSnapshot) -> dict:
    preview = snapshot.preview
    versioned_id = f"{snapshot.workflow_id}:{snapshot.revision}"
    answer = [
        f"订单 `{preview.order.order_id}` 的商品级售后",
        f"任务 `{snapshot.workflow_id}` · 版本 {snapshot.revision}",
    ]
    citations: dict[str, Citation] = {}
    for item in preview.goals:
        if item.decision:
            details = item.decision.explanation
            for citation in item.decision.citations:
                citations[citation.chunk_id] = citation
        elif item.blocked_by:
            prerequisites = "、".join(str(index + 1) for index in item.blocked_by)
            details = f"等待第 {prerequisites} 项通过资格核查。"
        elif item.goal.action == GoalAction.TRACK:
            status = (
                _ORDER_STATUS.get(item.line.fulfillment_status)
                if item.line.fulfillment_status
                else None
            )
            details = status or "暂无商品级物流状态"
            if item.line.tracking_no:
                details += f"，运单号 `{item.line.tracking_no}`"
        else:
            details = "核查未完成，请重试。"
        answer.append(
            f"{item.goal_index + 1}. **{item.line.name} · {_ACTION_LABEL[item.goal.action]}**：{details}"
        )

    examples = {
        "return_kind": "退货类型=质量问题",
        "proof_reference": "凭证编号=你的凭证编号",
        "resalable": "可二次销售=是",
    }
    input_options = {
        "return_kind": "退货类型可填「质量问题」或「无理由」。",
        "resalable": "请填写「是」或「否」。",
    }
    for follow_up in preview.follow_ups:
        for field in follow_up.fields:
            if field in examples:
                answer.append(
                    f"第 {follow_up.goal_index + 1} 项补充方式："
                    f"`补充售后 {versioned_id} {follow_up.goal_index + 1} {examples[field]}`。"
                    f"{input_options.get(field, '')}"
                )
            else:
                answer.append(f"第 {follow_up.goal_index + 1} 项需要商城核实订单信息。")
    if snapshot.message:
        answer.append(snapshot.message)

    action = None
    if snapshot.receipt:
        names = {item.line.line_id: item.line.name for item in preview.goals}
        for line in snapshot.receipt.items:
            status = "已取消" if line.status == "cancelled" else "退货申请已提交，等待审核"
            answer.append(f"- {names[line.line_id]}：{status}，售后单号 `{line.case_id}`。")
    elif snapshot.status == WorkflowState.READY and snapshot.quote:
        names = {item.line.line_id: item.line.name for item in preview.goals}
        quoted = "、".join(
            f"{names[line.line_id]}（{'取消' if line.action == 'cancel' else '退货'}）{_yuan(line.refund_cents)}"
            for line in snapshot.quote.lines
        )
        summary = f"确认提交 {quoted}。商品款合计 {_yuan(snapshot.quote.total_cents)}。"
        action = ActionProposal(
            action_id=versioned_id,
            tool_name="confirm_aftersales",
            arguments={"workflow_id": snapshot.workflow_id, "revision": snapshot.revision},
            risk=ToolRisk.WRITE,
            summary=summary,
        )
        answer.append(f"{summary}请点击「确认执行」，也可以发送 `确认售后 {versioned_id}`。")
    elif snapshot.status in {
        WorkflowState.NEEDS_INPUT,
        WorkflowState.NEEDS_RETRY,
        WorkflowState.NEEDS_REVIEW,
    }:
        answer.append(f"订单信息更新或检索恢复后，可发送 `重试售后 {versioned_id}`。")

    return {
        "final_answer": "\n\n".join(answer),
        "citations": list(citations.values()),
        "pending_action": action,
        "aftersale": ChatAftersale(
            workflow_id=snapshot.workflow_id,
            revision=snapshot.revision,
            status=snapshot.status.value,
            route=preview.plan.route.value,
        ),
    }


class AftersaleChat:
    def __init__(self, workflow: AftersaleWorkflowService) -> None:
        self._workflow = workflow

    async def reply(self, turn: AftersaleTurn, *, user_id: str, session_id: str) -> dict:
        try:
            if turn.kind == "start":
                order_ids = set(value.upper() for value in _ORDER_ID.findall(turn.text))
                if not order_ids:
                    return {"final_answer": _ASK_ORDER}
                if len(order_ids) != 1:
                    raise InvalidRequestError(
                        "一次只能核查一笔订单，请发一笔订单号及对应的商品和售后诉求。"
                    )
                if len(turn.text) > 2000:
                    raise InvalidRequestError(
                        "售后描述过长，请在 2000 字以内写明订单、商品和诉求。"
                    )
                request = PreviewRequest(
                    user_id=user_id, order_id=order_ids.pop(), message=turn.text
                )
                snapshot = await self._workflow.start(request, chat_session_id=session_id)
                return _format_snapshot(snapshot)
            return _format_snapshot(await self._continue(turn, user_id, session_id))
        except LLMProviderError as exc:
            return {
                "final_answer": "暂时无法理解这笔售后诉求，请在模型可用后重试或联系人工客服。",
                "error": exc.error_code.value,
            }
        except AppError as exc:
            answer = exc.message
            if exc.error_code == ErrorCode.IDEMPOTENCY_CONFLICT:
                if match := _VERSIONED_ID.match(turn.text):
                    answer += f"可发送 `查看售后 {match['id']}` 查看当前版本。"
            return {"final_answer": answer, "error": exc.error_code.value}

    async def _continue(
        self, turn: AftersaleTurn, user_id: str, session_id: str
    ) -> WorkflowSnapshot:
        if turn.kind == "view" and re.fullmatch(_WORKFLOW_ID, turn.text):
            return await self._workflow.get(turn.text, user_id, chat_session_id=session_id)

        parts = turn.text.split(maxsplit=1)
        match = _VERSIONED_ID.fullmatch(parts[0]) if parts else None
        if not match or turn.kind not in {"retry", "supply", "confirm"}:
            raise InvalidRequestError(_COMMAND_HELP)
        workflow_id = match["id"]
        revision = int(match["revision"])
        values = parts[1] if len(parts) == 2 else ""
        await self._workflow.get(workflow_id, user_id, chat_session_id=session_id)
        if turn.kind == "supply":
            inputs = [_goal_input(values)]
        elif values.strip():
            raise InvalidRequestError(_COMMAND_HELP)
        elif turn.kind == "confirm":
            return await self._workflow.confirm(
                workflow_id, WorkflowRevision(user_id=user_id, revision=revision)
            )
        else:
            inputs = []
        return await self._workflow.resume(
            workflow_id, ResumeWorkflow(user_id=user_id, revision=revision, inputs=inputs)
        )
