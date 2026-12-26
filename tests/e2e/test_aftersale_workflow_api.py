import json

from fastapi.testclient import TestClient
from sqlalchemy import select, text

from app.aftersales.adapters import RagPolicyAgent
from app.config.settings import clear_settings_cache
from app.main import create_app
from app.providers.fake import FakeLLMProvider
from app.repositories.models import (
    AftersaleCaseRow,
    AftersaleLineRow,
    AftersaleWorkflowRow,
    OrderItemRow,
)
from app.services.seed import seed_demo_data


def test_retry_resume_quote_and_atomic_confirmation(monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "sqlite+aiosqlite:///:memory:")
    checks: list[str] = []
    assess = RagPolicyAgent.assess

    async def intermittent_policy(self, index, goal, line):
        checks.append(goal.line_id)
        if goal.line_id == "SKU-CASE" and checks.count("SKU-CASE") == 1:
            raise RuntimeError("simulated policy failure")
        return await assess(self, index, goal, line)

    monkeypatch.setattr(RagPolicyAgent, "assess", intermittent_policy)
    clear_settings_cache()
    try:
        app = create_app()
        with TestClient(app) as client:

            async def seed() -> None:
                async with app.state.container.session_factory.begin() as session:
                    await seed_demo_data(session)

            async def change_trigger(enabled: bool) -> None:
                async with app.state.container.session_factory.begin() as session:
                    await session.execute(
                        text(
                            "CREATE TRIGGER fail_cancel BEFORE INSERT ON aftersale_cases "
                            "WHEN NEW.action = 'cancel' BEGIN SELECT RAISE(ABORT, 'injected'); END"
                            if enabled
                            else "DROP TRIGGER fail_cancel"
                        )
                    )

            async def stored_outcome() -> tuple[list[str], list[int], list[str]]:
                async with app.state.container.session_factory() as session:
                    lines = list(
                        await session.scalars(
                            select(AftersaleLineRow)
                            .join(OrderItemRow)
                            .where(OrderItemRow.order_id == "ORD20001")
                            .order_by(AftersaleLineRow.item_id)
                        )
                    )
                    cases = list(
                        await session.scalars(
                            select(AftersaleCaseRow).order_by(AftersaleCaseRow.item_id)
                        )
                    )
                    return (
                        [line.fulfillment_status for line in lines],
                        [line.refunded_cents for line in lines],
                        [case.case_id for case in cases],
                    )

            assert client.portal is not None
            client.portal.call(seed)
            path = "/api/v1/aftersales/workflows"
            payload = {
                "user_id": "u_demo",
                "order_id": "ORD20001",
                "goals": [
                    {"action": "return", "line_id": "SKU-HEADSET", "return_kind": "quality"},
                    {"action": "cancel", "line_id": "SKU-CASE"},
                ],
            }
            created = client.post(f"{path}/stream", json=payload)
            assert created.status_code == 200, created.text
            events = [
                json.loads(line.removeprefix("data: "))
                for line in created.text.splitlines()
                if line.startswith("data: ")
            ]
            assert events[0] == {
                "event": "progress",
                "data": {"node_id": "order", "state": "running"},
            }
            assert events[-1]["event"] == "workflow"
            first = events[-1]["data"]
            assert first["status"] == "needs_retry"
            assert first["quote"] is None
            path = f"{path}/{first['workflow_id']}"
            assert client.get(path, params={"user_id": "other"}).status_code == 404
            assert client.get(path, params={"user_id": "u_demo"}).json() == first
            assert (
                client.post(
                    f"{path}/confirm", json={"user_id": "u_demo", "revision": 1}
                ).status_code
                == 409
            )

            retry = client.post(f"{path}/resume", json={"user_id": "u_demo", "revision": 1})
            assert retry.status_code == 200, retry.text
            assert retry.json()["status"] == "needs_input"
            assert checks.count("SKU-HEADSET") == 1
            assert checks.count("SKU-CASE") == 2
            resume = client.post(
                f"{path}/resume",
                json={
                    "user_id": "u_demo",
                    "revision": 2,
                    "inputs": [{"goal_index": 0, "proof_reference": "DEMO-PROOF-001"}],
                },
            )
            assert resume.status_code == 200, resume.text
            result = resume.json()
            assert result["status"] == "ready"
            assert [line["refund_cents"] for line in result["quote"]["lines"]] == [29041, 4759]
            assert result["quote"]["total_cents"] == 33800
            assert checks.count("SKU-HEADSET") == checks.count("SKU-CASE") == 2

            confirmation = {"user_id": "u_demo", "revision": result["revision"]}
            payload["goals"][0]["proof_reference"] = "OTHER-PROOF"
            competing = client.post("/api/v1/aftersales/workflows", json=payload)
            assert competing.status_code == 201, competing.text
            assert competing.json()["status"] == "ready"
            client.portal.call(change_trigger, True)
            assert client.post(f"{path}/confirm", json=confirmation).status_code == 409
            assert client.portal.call(stored_outcome) == (["delivered", "paid"], [0, 0], [])
            assert client.get(path, params={"user_id": "u_demo"}).json() == result

            client.portal.call(change_trigger, False)
            confirmed = client.post(f"{path}/confirm", json=confirmation)
            assert confirmed.status_code == 200, confirmed.text
            receipt = confirmed.json()
            assert receipt["status"] == "confirmed"
            assert client.post(f"{path}/confirm", json=confirmation).json() == receipt
            competitor_id = competing.json()["workflow_id"]
            assert (
                client.post(
                    f"/api/v1/aftersales/workflows/{competitor_id}/confirm",
                    json={"user_id": "u_demo", "revision": 1},
                ).status_code
                == 409
            )
            assert client.portal.call(stored_outcome) == (
                ["refunding", "cancelled"],
                [0, 4759],
                receipt["receipt"]["aftersale_ids"],
            )
    finally:
        clear_settings_cache()


def test_pending_legacy_natural_language_quote_requires_reinterpretation(monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "sqlite+aiosqlite:///:memory:")
    clear_settings_cache()
    try:
        app = create_app()
        with TestClient(app) as client:
            container = app.state.container

            async def seed() -> None:
                async with container.session_factory.begin() as session:
                    await seed_demo_data(session)

            async def mark_legacy_quote(workflow_id: str) -> None:
                async with container.session_factory.begin() as session:
                    row = await session.get(AftersaleWorkflowRow, workflow_id)
                    assert row is not None
                    row.message = "耳机有质量问题想退。只有耳机可以退货，才检查能否取消保护套。"

            assert client.portal is not None
            client.portal.call(seed)
            root = "/api/v1/aftersales/workflows"
            response = client.post(
                root,
                json={
                    "user_id": "u_demo",
                    "order_id": "ORD20001",
                    "goals": [
                        {
                            "action": "return",
                            "line_id": "SKU-HEADSET",
                            "return_kind": "quality",
                            "proof_reference": "DEMO-PROOF-001",
                        }
                    ],
                },
            )
            assert response.status_code == 201, response.text
            old = response.json()
            assert old["quote"]["total_cents"] == 29041
            client.portal.call(mark_legacy_quote, old["workflow_id"])
            path = f"{root}/{old['workflow_id']}"
            request = {"user_id": "u_demo", "revision": old["revision"]}
            assert client.get(path, params={"user_id": "u_demo"}).json()["quote"] is None
            blocked = client.post(f"{path}/confirm", json=request)
            assert blocked.status_code == 409
            assert "重新核查" in blocked.json()["message"]

            monkeypatch.setattr(
                container.aftersale_preview_service._coordinator,
                "_llm",
                FakeLLMProvider(
                    {
                        '"lines"': json.dumps(
                            {
                                "goals": [
                                    {
                                        "action": "return",
                                        "line_id": "SKU-HEADSET",
                                        "return_kind": "quality",
                                    },
                                    {"action": "cancel", "line_id": "SKU-CASE"},
                                ],
                                "dependencies": [{"prerequisite": 0, "dependent": 1}],
                            }
                        ),
                    }
                ),
            )
            refreshed = client.post(f"{path}/resume", json=request)
            assert refreshed.status_code == 200, refreshed.text
            revised = refreshed.json()
            assert revised["preview"]["plan"]["route"] == "dag"
            assert revised["quote"]["total_cents"] == 33800
            assert (
                client.post(
                    f"{path}/confirm", json={**request, "revision": revised["revision"]}
                ).json()["status"]
                == "confirmed"
            )
    finally:
        clear_settings_cache()
