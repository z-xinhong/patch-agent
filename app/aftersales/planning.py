"""Interpret requests, choose a route, and assemble an aftersales preview."""

import json
import logging
import re
from collections import Counter
from dataclasses import dataclass
from graphlib import TopologicalSorter
from typing import Literal

from pydantic import BaseModel, Field

from app.aftersales.schemas import (
    INTERPRETATION_VERSION,
    AftersaleGoal,
    FollowUp,
    GoalAction,
    GoalDependency,
    GoalPreview,
    NodeKind,
    OrderFacts,
    PreviewRequest,
    PreviewResponse,
    ResolvedGoals,
    Route,
    TaskNode,
    TaskPlan,
)
from app.core.exceptions import InvalidRequestError, LLMOutputError, LLMProviderError
from app.providers.base import LLMProvider
from app.providers.json_parser import parse_model

logger = logging.getLogger(__name__)

_INTERPRET_SYSTEM = """解析当前订单的售后诉求，返回一个 JSON 对象，包含 goals、dependencies 和 clarification。
goals 的每项包含 action（track、return 或 cancel）、目录中的 line_id、可选 reason 和 return_kind（quality、no_reason 或 null）。
dependencies 的每项包含 prerequisite 和 dependent，分别表示前置目标和后续目标的从 0 开始的下标。
即使后续操作带有「只有……才」「如果……就」等条件，也必须同时提取两个目标，再用依赖表达执行条件。不要提前判断资格，不要省略后续任务。
只有用户明确要求一个目标通过申请资格核查后才处理另一个目标时才加边。发货状态等同一目标的判断条件、共享订单、优惠和合计退款不构成目标依赖。
例如目录中的 H 是耳机、C 是保护套。输入「只有耳机符合退货资格时，才检查能否取消保护套」应输出：
{"goals":[{"action":"return","line_id":"H"},{"action":"cancel","line_id":"C"}],"dependencies":[{"prerequisite":0,"dependent":1}],"clarification":""}
输入「耳机有质量问题想退，保护套也想取消」应输出：
{"goals":[{"action":"return","line_id":"H","return_kind":"quality"},{"action":"cancel","line_id":"C"}],"dependencies":[],"clarification":""}
实际回答只能使用当前订单目录的 line_id。商品、动作或条件无法确认时，goals 和 dependencies 都置空，在 clarification 中用中文追问。不要猜测商品、原因或凭证。"""

# Recognize explicit inter-goal conditions before relying on model output. A
# condition on a fact (e.g. “如果还没发货就取消”) has no prerequisite action.
_CONDITIONS = (
    re.compile(
        r"(?:只有|仅当|仅在|如果|假如|倘若|要是|若)"
        r"(?P<before>[^。！？；\n]+?)(?:才|就|则|再)(?P<after>[^。！？；\n]+)"
    ),
    re.compile(
        r"(?P<before>[^。！？；，,\n]+?)(?:之后|以后|后)[，,\s]*(?:才|再)"
        r"(?P<after>[^。！？；\n]+)"
    ),
)
_ACTION_TEXT = {
    GoalAction.RETURN: re.compile(
        r"退货|(?:能|可|想)退(?!款|还|回|差|运费)|^退(?!款|还|回|差|运费)"
    ),
    GoalAction.CANCEL: re.compile(r"取消|撤单"),
    GoalAction.TRACK: re.compile(r"物流|快递单号"),
}


class InterpretedRequest(BaseModel):
    goals: list[AftersaleGoal] = Field(max_length=8)
    dependencies: tuple[GoalDependency, ...] = Field(max_length=28)
    clarification: str = Field(default="", max_length=256)


@dataclass(frozen=True)
class ActionCue:
    actions: frozenset[GoalAction]
    line_ids: frozenset[str]

    def matches(self, goal: AftersaleGoal) -> bool:
        return goal.action in self.actions and (not self.line_ids or goal.line_id in self.line_ids)


def _action_cue(clause: str, order: OrderFacts) -> ActionCue:
    lowered = clause.casefold()
    # Longer labels win when an item name also appears inside another item name.
    aliases = [
        (alias, line.line_id)
        for line in order.lines
        for alias in {line.line_id.casefold(), line.sku.casefold(), line.name.casefold()}
        if alias and alias in lowered
    ]
    return ActionCue(
        actions=frozenset(
            action for action, pattern in _ACTION_TEXT.items() if pattern.search(clause.strip())
        ),
        line_ids=frozenset(
            line_id
            for alias, line_id in aliases
            if not any(alias != longer and alias in longer for longer, _ in aliases)
        ),
    )


def _conditional_cues(message: str, order: OrderFacts) -> list[tuple[ActionCue, ActionCue]]:
    cues = []
    for pattern in _CONDITIONS:
        for match in pattern.finditer(message):
            before = _action_cue(match["before"], order)
            after = _action_cue(match["after"], order)
            if not before.actions.intersection({GoalAction.RETURN, GoalAction.CANCEL}):
                continue
            # Self-conditions can refer to the same action, such as “能退就退货”.
            separate_product = (
                before.line_ids and after.line_ids and before.line_ids.isdisjoint(after.line_ids)
            )
            if after.actions and (before.actions.isdisjoint(after.actions) or separate_product):
                cues.append((before, after))
    return cues


def _dependency_map(
    goals: list[AftersaleGoal], dependencies: tuple[GoalDependency, ...]
) -> dict[int, list[int]]:
    parents: dict[int, list[int]] = {index: [] for index in range(len(goals))}
    for edge in dependencies:
        before, after = edge.prerequisite, edge.dependent
        if before not in parents or after not in parents:
            raise ValueError("依赖引用了不存在的任务。")
        if goals[before].action == GoalAction.TRACK:
            raise ValueError("查物流无法作为资格判断的前置任务。")
        if before not in parents[after]:
            parents[after].append(before)
    try:
        TopologicalSorter(parents).prepare()
    except ValueError as exc:
        raise ValueError("依赖有循环，前置和后续任务必须按真实先后关系排列。") from exc
    return parents


def _validate_interpretation(
    interpreted: InterpretedRequest,
    order: OrderFacts,
    cues: list[tuple[ActionCue, ActionCue]],
) -> None:
    goals = interpreted.goals
    if not goals:
        raise ValueError("缺少要核查的任务。")
    counts = Counter(line.line_id for line in order.lines)
    if any(counts[goal.line_id] != 1 for goal in goals):
        raise ValueError("商品必须从当前订单目录中唯一匹配。")
    if len({(goal.line_id, goal.action) for goal in goals}) != len(goals):
        raise ValueError("任务重复，同一商品与操作只保留一次。")
    _dependency_map(goals, interpreted.dependencies)
    for before, after in cues:
        if not any(
            before.matches(goals[edge.prerequisite]) and after.matches(goals[edge.dependent])
            for edge in interpreted.dependencies
        ):
            raise ValueError(
                "原文包含明确的前置资格和后续操作，请保留两项目标并补齐方向正确的依赖。"
            )


class CoordinatorAgent:
    def __init__(self, llm: LLMProvider | None = None) -> None:
        self._llm = llm

    async def resolve_goals(self, request: PreviewRequest, order: OrderFacts) -> ResolvedGoals:
        if request.goals is not None:
            return ResolvedGoals(request.goals)
        if self._llm is None:
            raise LLMProviderError("natural-language aftersales requires a configured model")
        message = request.message or ""
        cues = _conditional_cues(message, order)
        payload = {
            "message": message,
            "lines": [{"line_id": line.line_id, "name": line.name} for line in order.lines],
        }
        for attempt in range(2):
            response = await self._llm.generate(
                [
                    {"role": "system", "content": _INTERPRET_SYSTEM},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                ],
                temperature=0,
                max_tokens=3072 if attempt == 0 else 4096,
                response_format={"type": "json_object"},
            )
            try:
                interpreted = parse_model(response.content, InterpretedRequest)
            except LLMOutputError:
                feedback = "上次结果缺少合法 JSON 或必填字段，请完整输出 goals、dependencies 和 clarification。"
            else:
                if interpreted.clarification.strip() and not cues:
                    raise InvalidRequestError(interpreted.clarification.strip())
                try:
                    _validate_interpretation(interpreted, order, cues)
                except ValueError as exc:
                    feedback = str(exc)
                else:
                    if interpreted.clarification.strip():
                        raise InvalidRequestError(interpreted.clarification.strip())
                    return ResolvedGoals(
                        [
                            goal.model_copy(update={"proof_reference": None, "resalable": None})
                            for goal in interpreted.goals
                        ],
                        interpreted.dependencies,
                    )
            payload["feedback"] = feedback
            logger.info("aftersales_interpretation_incomplete", extra={"attempt": attempt + 1})
        if cues:
            raise InvalidRequestError(
                "请确认条件的两端。先检查哪件商品的什么资格，通过后再检查哪件商品的什么操作？"
            )
        raise InvalidRequestError("暂时无法确认完整的售后诉求，请逐项说明商品、操作和先后条件。")

    async def plan(
        self,
        goals: list[AftersaleGoal],
        *,
        dependencies: tuple[GoalDependency, ...] | None = None,
    ) -> TaskPlan:
        if len({(goal.line_id, goal.action) for goal in goals}) != len(goals):
            raise InvalidRequestError("duplicate aftersales goal")

        order = TaskNode(id="order", kind=NodeKind.LOAD_ORDER)
        indices = tuple(range(len(goals)))
        aftersale_count = sum(goal.action != GoalAction.TRACK for goal in goals)
        parents = _dependency_map(goals, dependencies or ())
        source: Literal["model", "rules"] = "model" if dependencies is not None else "rules"
        version = INTERPRETATION_VERSION if dependencies is not None else None
        if aftersale_count <= 1 and not any(parents.values()):
            check = TaskNode(
                id="check",
                kind=NodeKind.CHECK_GOALS,
                depends_on=(order.id,),
                goal_indices=indices,
            )
            return TaskPlan(
                route=Route.TEMPLATE if aftersale_count else Route.DIRECT,
                nodes=(order, check),
                result_node_id=check.id,
                source=source,
                interpretation_version=version,
            )

        checks = tuple(
            TaskNode(
                id=f"check-{index + 1}",
                kind=NodeKind.CHECK_GOALS,
                depends_on=(order.id, *(f"check-{parent + 1}" for parent in parents[index])),
                goal_indices=(index,),
            )
            for index in indices
        )
        collect = TaskNode(
            id="collect", kind=NodeKind.COLLECT, depends_on=tuple(node.id for node in checks)
        )
        return TaskPlan(
            route=Route.DAG,
            nodes=(order, *checks, collect),
            result_node_id=collect.id,
            source=source,
            interpretation_version=version,
        )

    def summarize(
        self, order: OrderFacts, plan: TaskPlan, previews: tuple[GoalPreview, ...]
    ) -> PreviewResponse:
        goals = sorted(previews, key=lambda preview: preview.goal_index)
        follow_ups = [
            FollowUp(
                goal_index=preview.goal_index,
                line_id=preview.line.line_id,
                fields=preview.decision.missing_fields,
                question=preview.decision.explanation,
            )
            for preview in goals
            if preview.decision and preview.decision.status == "missing_information"
        ]
        return PreviewResponse(order=order, plan=plan, goals=goals, follow_ups=follow_ups)
