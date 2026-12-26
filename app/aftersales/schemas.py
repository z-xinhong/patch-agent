"""Contracts for structured goals, task plans, and aftersales evidence."""

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, computed_field, model_validator
from pydantic_core import PydanticCustomError

from app.core.enums import OrderStatus
from app.schemas.order import OrderItem
from app.schemas.retrieval import Citation

INTERPRETATION_VERSION = 1


class GoalAction(StrEnum):
    TRACK = "track"
    RETURN = "return"
    CANCEL = "cancel"


class ReturnKind(StrEnum):
    QUALITY = "quality"
    NO_REASON = "no_reason"


class AftersaleGoal(BaseModel):
    action: GoalAction
    line_id: str = Field(min_length=1, max_length=64)
    reason: str | None = Field(default=None, max_length=256)
    return_kind: ReturnKind | None = None
    proof_reference: str | None = Field(default=None, max_length=256)
    resalable: bool | None = None


class GoalDependency(BaseModel):
    prerequisite: int = Field(ge=0, strict=True)
    dependent: int = Field(ge=0, strict=True)


@dataclass(frozen=True)
class ResolvedGoals:
    goals: list[AftersaleGoal]
    # None denotes structured input whose goals have no implicit dependencies.
    dependencies: tuple[GoalDependency, ...] | None = None


class PreviewRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=64)
    order_id: str = Field(min_length=1, max_length=32)
    goals: list[AftersaleGoal] | None = Field(default=None, min_length=1, max_length=8)
    message: str | None = Field(default=None, min_length=1, max_length=2000)

    @model_validator(mode="after")
    def validate_input_mode(self) -> "PreviewRequest":
        if (self.goals is None) == (self.message is None):
            raise PydanticCustomError(
                "aftersales_input", "provide exactly one of goals and message"
            )
        return self


class Route(StrEnum):
    DIRECT = "direct"
    TEMPLATE = "template"
    DAG = "dag"


class NodeKind(StrEnum):
    LOAD_ORDER = "load_order"
    CHECK_GOALS = "check_goals"
    COLLECT = "collect"


class TaskNode(BaseModel):
    id: str
    kind: NodeKind
    depends_on: tuple[str, ...] = ()
    goal_indices: tuple[int, ...] = ()


class TaskPlan(BaseModel):
    route: Route
    nodes: tuple[TaskNode, ...]
    result_node_id: str
    source: Literal["rules", "model", "fallback"] = "rules"
    interpretation_version: int | None = None


class OrderLineFacts(OrderItem):
    line_id: str
    item_id: int | None = None
    fulfillment_status: OrderStatus | None = None
    discount_cents: int | None = Field(default=None, ge=0)
    paid_cents: int | None = Field(default=None, ge=0)
    refunded_cents: int | None = Field(default=None, ge=0)
    delivered_at: datetime | None = None
    tracking_no: str | None = None


class OrderFacts(BaseModel):
    order_id: str
    status: OrderStatus
    paid_at: datetime | None = None
    delivered_at: datetime | None = None
    tracking_no: str | None = None
    lines: list[OrderLineFacts]


class PolicyEvidence(BaseModel):
    citation: Citation
    policy_version: str
    excerpt: str


class GoalPreview(BaseModel):
    goal_index: int
    goal: AftersaleGoal
    line: OrderLineFacts
    status: Literal[
        "facts_loaded",
        "evidence_found",
        "evidence_missing",
        "retrieval_failed",
        "failed",
        "blocked",
    ]
    evidence: list[PolicyEvidence] = Field(default_factory=list)
    decision: "PolicyDecision | None" = None
    blocked_by: list[int] = Field(default_factory=list)


class PolicyDecision(BaseModel):
    goal_index: int
    status: Literal["eligible", "ineligible", "missing_information", "missing_evidence"]
    explanation: str
    missing_fields: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)


class FollowUp(BaseModel):
    goal_index: int
    line_id: str
    fields: list[str]
    question: str


class PreviewResponse(BaseModel):
    order: OrderFacts
    plan: TaskPlan
    goals: list[GoalPreview]
    follow_ups: list[FollowUp] = Field(default_factory=list)


class RefundLine(BaseModel):
    line_id: str
    action: Literal["return", "cancel"]
    refund_cents: int = Field(ge=0)


class RefundQuote(BaseModel):
    lines: list[RefundLine]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_cents(self) -> int:
        return sum(line.refund_cents for line in self.lines)


class ExecutionReceipt(BaseModel):
    proposal_id: str
    aftersale_ids: list[str]
    items: list["ExecutedLine"] = Field(default_factory=list)


class ExecutedLine(RefundLine):
    case_id: str
    status: Literal["cancelled", "return_requested"]


class WorkflowState(StrEnum):
    NEEDS_INPUT = "needs_input"
    NEEDS_RETRY = "needs_retry"
    NEEDS_REVIEW = "needs_review"
    READY = "ready"
    COMPLETE = "complete"
    CONFIRMED = "confirmed"


class NodeProgress(BaseModel):
    node_id: str
    state: Literal["running", "completed", "waiting_information", "failed", "blocked"]


class WorkflowSnapshot(BaseModel):
    workflow_id: str
    revision: int
    chat_session_id: str | None = None
    status: WorkflowState
    updated_at: datetime
    preview: PreviewResponse
    progress: list[NodeProgress]
    quote: RefundQuote | None = None
    receipt: ExecutionReceipt | None = None
    message: str | None = None


class WorkflowRevision(BaseModel):
    user_id: str = Field(min_length=1, max_length=64)
    revision: int = Field(ge=1)


class GoalInput(BaseModel):
    goal_index: int = Field(ge=0, le=7)
    return_kind: ReturnKind | None = None
    proof_reference: str | None = Field(default=None, min_length=1, max_length=256)
    resalable: bool | None = None


class ResumeWorkflow(WorkflowRevision):
    inputs: list[GoalInput] = Field(default_factory=list, max_length=8)
