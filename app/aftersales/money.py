"""Deterministic order discounts and whole-line merchandise quotes."""

from collections.abc import Mapping, Sequence

from app.aftersales.schemas import GoalAction, GoalPreview, RefundLine, RefundQuote


def allocate_discount(subtotals: Mapping[int, int], discount_cents: int) -> dict[int, int]:
    total = sum(subtotals.values())
    if any(amount < 0 for amount in subtotals.values()) or not 0 <= discount_cents <= total:
        raise ValueError("invalid discount or merchandise amounts")
    if total == 0:
        return dict.fromkeys(subtotals, 0)
    shares = {
        item_id: divmod(amount * discount_cents, total) for item_id, amount in subtotals.items()
    }
    allocation = {item_id: share for item_id, (share, _) in shares.items()}
    remainder_order = sorted(shares, key=lambda item_id: (-shares[item_id][1], item_id))
    for item_id in remainder_order[: discount_cents - sum(allocation.values())]:
        allocation[item_id] += 1
    return allocation


def quote_refund(goals: Sequence[GoalPreview]) -> RefundQuote:
    lines: list[RefundLine] = []
    seen: set[str] = set()
    for goal in goals:
        if goal.decision is None or goal.decision.status != "eligible":
            continue
        line = goal.line
        if (
            line.paid_cents is None
            or line.refunded_cents is None
            or line.discount_cents is None
            or line.paid_cents + line.discount_cents != line.quantity * line.unit_price_cents
            or line.refunded_cents > line.paid_cents
        ):
            raise ValueError(f"{line.name}的实付、分摊或已退金额需要商城核实。")
        if line.line_id in seen:
            raise ValueError(f"{line.name}只能选择一项售后操作。")
        seen.add(line.line_id)
        lines.append(
            RefundLine(
                line_id=line.line_id,
                action="cancel" if goal.goal.action == GoalAction.CANCEL else "return",
                refund_cents=line.paid_cents - line.refunded_cents,
            )
        )
    return RefundQuote(lines=lines)
