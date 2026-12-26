from fastapi.testclient import TestClient

from app.config.settings import clear_settings_cache
from app.main import create_app
from app.repositories.models import OrderItemRow, OrderRow


def test_aftersales_preview_uses_existing_order_and_retrieval(monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "sqlite+aiosqlite:///:memory:")
    clear_settings_cache()
    try:
        app = create_app()
        with TestClient(app) as client:

            async def add_order() -> None:
                async with app.state.container.session_factory() as session:
                    session.add(
                        OrderRow(
                            order_id="PREVIEW-1",
                            user_id="preview-user",
                            status="shipped",
                            total_cents=29900,
                            tracking_no="SHIP-1",
                            items=[
                                OrderItemRow(
                                    sku="SKU-HEADSET",
                                    name="降噪耳机",
                                    quantity=1,
                                    unit_price_cents=29900,
                                ),
                                OrderItemRow(
                                    sku="SKU-CASE",
                                    name="保护套",
                                    quantity=1,
                                    unit_price_cents=1000,
                                ),
                            ],
                        )
                    )
                    await session.commit()

            assert client.portal is not None
            client.portal.call(add_order)
            endpoint = "/api/v1/aftersales/preview"
            payload = {"user_id": "preview-user", "order_id": "PREVIEW-1"}
            headsets = {"line_id": "SKU-HEADSET"}
            cases = {"line_id": "SKU-CASE"}
            tracks = [{"action": "track", **line} for line in (headsets, cases)]
            returns = {"action": "return", "reason": "质量问题", **headsets}
            cancels = {"action": "cancel", **cases}

            direct = client.post(endpoint, json={**payload, "goals": tracks})
            assert direct.status_code == 200
            assert direct.json()["plan"]["route"] == "direct"
            assert direct.json()["order"]["tracking_no"] == "SHIP-1"
            assert [goal["status"] for goal in direct.json()["goals"]] == ["facts_loaded"] * 2

            template = client.post(endpoint, json={**payload, "goals": [returns]})
            assert template.status_code == 200
            assert template.json()["plan"]["route"] == "template"
            assert template.json()["goals"][0]["decision"]["status"] == "missing_information"

            combined = client.post(endpoint, json={**payload, "goals": [returns, cancels]})
            assert combined.status_code == 200
            plan = combined.json()["plan"]
            assert plan["route"] == "dag"
            assert [node["depends_on"] for node in plan["nodes"]] == [
                [],
                ["order"],
                ["order"],
                ["check-1", "check-2"],
            ]
            return_preview, cancel_preview = combined.json()["goals"]
            assert return_preview["status"] == cancel_preview["status"] == "evidence_found"
            assert return_preview["line"]["paid_cents"] is None
            assert return_preview["decision"]["missing_fields"] == ["delivered_at"]
            assert cancel_preview["decision"]["missing_fields"] == ["fulfillment_status"]
            assert [item["line_id"] for item in combined.json()["follow_ups"]] == [
                "SKU-HEADSET",
                "SKU-CASE",
            ]
            assert any(
                evidence["citation"]["section"] == "商品级取消"
                for evidence in cancel_preview["evidence"]
            )
            for goal in (return_preview, cancel_preview):
                assert all(evidence["citation"]["chunk_id"] for evidence in goal["evidence"])

            other_user = client.post(
                endpoint, json={**payload, "user_id": "other-user", "goals": tracks}
            )
            assert other_user.status_code == 400
            assert "order not found" in other_user.json()["message"]
    finally:
        clear_settings_cache()
