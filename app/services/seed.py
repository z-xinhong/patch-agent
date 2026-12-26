"""Demo data seeding."""

from datetime import timedelta

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.aftersales.money import allocate_discount
from app.core.enums import OrderStatus
from app.core.time import utcnow
from app.repositories.models import AftersaleLineRow, OrderItemRow, OrderRow, ProductRow


async def seed_demo_data(session: AsyncSession) -> None:
    """Insert missing demo rows without changing existing orders or products."""
    now = utcnow()
    products = [
        ProductRow(
            sku="SKU-HEADSET",
            name="降噪耳机 Pro",
            category="数码",
            price_cents=29900,
            inventory=42,
            tags="耳机,降噪",
            description="头戴式主动降噪耳机",
        ),
        ProductRow(
            sku="SKU-MUG-CUSTOM",
            name="定制马克杯",
            category="家居",
            price_cents=3900,
            inventory=200,
            tags="定制,杯子",
            description="支持印字的定制杯，定制商品不适用7天无理由",
        ),
        ProductRow(
            sku="SKU-TEE",
            name="纯棉T恤",
            category="服饰",
            price_cents=7900,
            inventory=0,
            tags="衣服,基础款",
            description="基础纯棉短袖",
        ),
        ProductRow(
            sku="SKU-CASE",
            name="耳机保护套",
            category="数码",
            price_cents=4900,
            inventory=50,
            tags="耳机,保护套",
            description="降噪耳机保护套",
        ),
    ]
    for product in products:
        if await session.get(ProductRow, product.sku) is None:
            session.add(product)
    orders = [
        OrderRow(
            order_id="ORD10001",
            user_id="u_demo",
            status=OrderStatus.SHIPPED.value,
            total_cents=29900,
            created_at=now - timedelta(days=3),
            paid_at=now - timedelta(days=3),
            shipped_at=now - timedelta(days=2),
            tracking_no="SF1234567890",
            receiver_city="上海",
        ),
        OrderRow(
            order_id="ORD10002",
            user_id="u_demo",
            status=OrderStatus.DELIVERED.value,
            total_cents=3900,
            created_at=now - timedelta(days=20),
            paid_at=now - timedelta(days=20),
            shipped_at=now - timedelta(days=19),
            delivered_at=now - timedelta(days=12),
            tracking_no="YT998877",
            receiver_city="北京",
        ),
        OrderRow(
            order_id="ORD10003",
            user_id="u_demo",
            status=OrderStatus.PAID.value,
            total_cents=7900,
            created_at=now - timedelta(hours=5),
            paid_at=now - timedelta(hours=5),
            receiver_city="杭州",
        ),
    ]
    for order in orders:
        if await session.get(OrderRow, order.order_id) is None:
            session.add(order)
    items = [
        OrderItemRow(
            order_id="ORD10001",
            sku="SKU-HEADSET",
            name="降噪耳机 Pro",
            quantity=1,
            unit_price_cents=29900,
            customized=False,
        ),
        OrderItemRow(
            order_id="ORD10002",
            sku="SKU-MUG-CUSTOM",
            name="定制马克杯",
            quantity=1,
            unit_price_cents=3900,
            customized=True,
        ),
        OrderItemRow(
            order_id="ORD10003",
            sku="SKU-TEE",
            name="纯棉T恤",
            quantity=1,
            unit_price_cents=7900,
            customized=False,
        ),
    ]
    existing_items = set(
        (await session.execute(select(OrderItemRow.order_id, OrderItemRow.sku))).all()
    )
    session.add_all(item for item in items if (item.order_id, item.sku) not in existing_items)
    await _seed_combined_order(session)


async def _seed_combined_order(session: AsyncSession) -> None:
    if await session.get(OrderRow, "ORD20001") is not None:
        return
    now = utcnow()
    order = OrderRow(
        order_id="ORD20001",
        user_id="u_demo",
        status=OrderStatus.SHIPPED.value,
        created_at=now - timedelta(days=3),
        paid_at=now - timedelta(days=3),
        tracking_no="SF20001",
        items=[
            OrderItemRow(
                sku="SKU-HEADSET", name="降噪耳机 Pro", quantity=1, unit_price_cents=29900
            ),
            OrderItemRow(sku="SKU-CASE", name="耳机保护套", quantity=1, unit_price_cents=4900),
        ],
    )
    coupon = 1000
    order.total_cents = sum(item.unit_price_cents * item.quantity for item in order.items) - coupon
    session.add(order)
    await session.flush()
    subtotals = {item.id: item.unit_price_cents * item.quantity for item in order.items}
    allocation = allocate_discount(subtotals, coupon)
    session.add_all(
        AftersaleLineRow(
            item_id=item.id,
            fulfillment_status=(
                OrderStatus.DELIVERED.value if item.sku == "SKU-HEADSET" else OrderStatus.PAID.value
            ),
            discount_cents=allocation[item.id],
            paid_cents=subtotals[item.id] - allocation[item.id],
            delivered_at=now - timedelta(days=1) if item.sku == "SKU-HEADSET" else None,
            tracking_no=order.tracking_no if item.sku == "SKU-HEADSET" else None,
        )
        for item in order.items
    )
