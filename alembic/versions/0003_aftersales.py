"""Add item-level payment, workflow checkpoints, and aftersale cases."""

import sqlalchemy as sa

from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "aftersale_lines",
        sa.Column("item_id", sa.Integer(), sa.ForeignKey("order_items.id"), primary_key=True),
        sa.Column("fulfillment_status", sa.String(32), nullable=False),
        sa.Column("discount_cents", sa.Integer(), nullable=False),
        sa.Column("paid_cents", sa.Integer(), nullable=False),
        sa.Column("refunded_cents", sa.Integer(), nullable=False),
        sa.Column("delivered_at", sa.DateTime(timezone=True)),
        sa.Column("tracking_no", sa.String(64)),
    )
    op.create_table(
        "aftersale_workflows",
        sa.Column("workflow_id", sa.String(32), primary_key=True),
        sa.Column("order_id", sa.String(32), sa.ForeignKey("orders.order_id"), nullable=False),
        sa.Column("user_id", sa.String(64), nullable=False),
        sa.Column("revision", sa.Integer(), nullable=False),
        sa.Column("message", sa.Text()),
        sa.Column("snapshot", sa.Text(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_aftersale_workflows_order_id", "aftersale_workflows", ["order_id"])
    op.create_index("ix_aftersale_workflows_user_id", "aftersale_workflows", ["user_id"])
    op.create_table(
        "aftersale_cases",
        sa.Column("case_id", sa.String(32), primary_key=True),
        sa.Column("item_id", sa.Integer(), sa.ForeignKey("order_items.id"), nullable=False),
        sa.Column(
            "workflow_id",
            sa.String(32),
            sa.ForeignKey("aftersale_workflows.workflow_id"),
            nullable=False,
        ),
        sa.Column("action", sa.String(16), nullable=False),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("refund_cents", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("item_id"),
    )
    op.create_index("ix_aftersale_cases_workflow_id", "aftersale_cases", ["workflow_id"])


def downgrade() -> None:
    op.drop_table("aftersale_cases")
    op.drop_table("aftersale_workflows")
    op.drop_table("aftersale_lines")
