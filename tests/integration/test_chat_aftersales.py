import json

import httpx
import pytest
from pydantic import SecretStr
from sqlalchemy import select
from sse_starlette.sse import AppStatus

from app.aftersales.adapters import RagPolicyAgent
from app.aftersales.chat import match_turn
from app.aftersales.schemas import PolicyEvidence
from app.config.settings import Settings
from app.main import create_app
from app.providers.fake import FakeLLMProvider
from app.repositories.models import AftersaleCaseRow
from app.schemas.retrieval import Citation
from app.services import container as composition
from app.services.seed import seed_demo_data

REQUEST = "只有耳机符合退货资格才检查保护套能否取消，耳机是质量问题。"


@pytest.mark.parametrize(
    "query",
    [
        "你好",
        "定制商品有质量问题能退货吗？",
        "这款商品可以退货吗？",
        "ORD20001 的物流到哪了？",
        "帮我查 ORD20001 的退款进度",
        "ORD20001 退货的钱什么时候到？",
        "ORD20001 的取消状态是什么？",
        "取消订单ORD10003",
        "帮我取消这单",
        "帮我申请退货 ORD10002",
        "如果不能退货就能取消吗？",
    ],
)
def test_unrelated_and_legacy_requests_keep_their_original_path(query: str) -> None:
    assert match_turn(query, [], None) is None


@pytest.mark.parametrize(
    "query",
    [
        REQUEST,
        "这单的耳机还能退吗？",
        "这单耳机可以退吗？",
        "ORD20001 的耳机能否退？",
        "帮我查查ORD20001里的耳机能不能退货",
        "ORD20001 质量问题退货",
        "ORD20001 的保护套如果没发货就帮我取消",
    ],
)
def test_item_level_aftersale_requests_match(query: str) -> None:
    turn = match_turn(query, [], None)
    assert turn is not None and turn.kind == "start"


async def test_chat_handoff_resumes_and_confirms_the_same_workflow(tmp_path, monkeypatch) -> None:
    # The SSE library caches its shutdown event across apps in the test process.
    monkeypatch.setattr(AppStatus, "should_exit_event", None)
    model = FakeLLMProvider(
        {
            REQUEST: json.dumps(
                {
                    "goals": [
                        {"action": "return", "line_id": "SKU-HEADSET", "return_kind": "quality"},
                        {"action": "cancel", "line_id": "SKU-CASE"},
                    ],
                    "dependencies": [{"prerequisite": 0, "dependent": 1}],
                    "clarification": "",
                }
            )
        }
    )
    monkeypatch.setattr(composition, "DeepSeekProvider", lambda settings: model)

    async def search(self, goal, line) -> list[PolicyEvidence]:
        title, section = (
            ("return_policy", "质量问题")
            if goal.action == "return"
            else ("aftersale_combined", "商品级取消")
        )
        return [
            PolicyEvidence(
                citation=Citation(title=title, section=section, document_id=title, chunk_id=title),
                policy_version="v1",
                excerpt="test policy evidence",
            )
        ]

    monkeypatch.setattr(RagPolicyAgent, "search", search)
    settings = Settings(
        app_env="testing",
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'chat.db'}",
        deepseek_api_key=SecretStr("fake"),
    )
    container = await composition.build_container(settings)
    try:
        async with container.session_factory.begin() as session:
            await seed_demo_data(session)
        app = create_app(settings)
        app.state.container = container
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:

            async def chat(message, *, stream=False, **fields):
                endpoint = "/api/v1/chat/stream" if stream else "/api/v1/chat"
                response = await client.post(
                    endpoint, json={"message": message, "user_id": "u_demo", **fields}
                )
                assert response.status_code == 200, response.text
                if not stream:
                    return response.json()
                events = [
                    json.loads(line.removeprefix("data: "))
                    for line in response.text.splitlines()
                    if line.startswith("data: ")
                ]
                return events

            missing = await chat(REQUEST)
            assert missing["strategy"] == "agent"
            assert missing["aftersale"] is None
            assert "订单号" in missing["answer"]
            session_id = missing["session_id"]

            events = await chat("ORD20001", stream=True, session_id=session_id)
            nodes = [event["node"] for event in events if event["event"] == "node"]
            assert nodes.index("coordinate_agent") < nodes.index("handle_aftersales")
            assert "execute_tools" not in nodes and "execute_multi_agent" not in nodes
            started = next(event["data"] for event in events if event["event"] == "answer")
            workflow = started["aftersale"]
            assert workflow["route"] == "dag"
            assert workflow["status"] == "needs_input"
            assert started["pending_action"] is None
            assert "等待第 1 项" in started["answer"]
            assert started["citations"][0]["title"] == "return_policy"
            workflow_id = workflow["workflow_id"]

            command = f"补充售后 {workflow_id}:1 1 凭证编号=DEMO-001"
            ready = await chat(command, session_id=session_id)
            assert ready["aftersale"]["workflow_id"] == workflow_id
            assert ready["aftersale"]["status"] == "ready"
            assert "¥338.00" in ready["answer"]
            action = ready["pending_action"]["action_id"]
            assert action == f"{workflow_id}:2"

            async with container.session_factory() as session:
                assert list(await session.scalars(select(AftersaleCaseRow))) == []

            wrong_session = await chat("确认执行", confirm_action_id=action)
            assert wrong_session["error_code"] == "INVALID_REQUEST"

            unrelated = await chat("确认", session_id=session_id)
            assert unrelated["aftersale"] is None

            confirmed = await chat("确认执行", session_id=session_id, confirm_action_id=action)
            assert confirmed["aftersale"]["status"] == "confirmed"
            assert confirmed["pending_action"] is None
            assert "退货申请已提交" in confirmed["answer"] and "已取消" in confirmed["answer"]
            repeated = await chat("确认执行", session_id=session_id, confirm_action_id=action)
            assert repeated["answer"] == confirmed["answer"]

            legacy = await chat("取消订单 ORD10003", session_id=session_id)
            assert legacy["pending_action"]["tool_name"] == "cancel_order"
            assert legacy["aftersale"] is None

        async with container.session_factory() as session:
            cases = list(await session.scalars(select(AftersaleCaseRow)))
            assert sorted(case.status for case in cases) == ["cancelled", "return_requested"]
    finally:
        await container.aclose()


async def test_agent_chooses_execution_by_planned_specialists(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(AppStatus, "should_exit_event", None)
    model = FakeLLMProvider()
    monkeypatch.setattr(composition, "DeepSeekProvider", lambda settings: model)
    settings = Settings(
        app_env="testing",
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'chat.db'}",
        deepseek_api_key=SecretStr("fake"),
    )
    container = await composition.build_container(settings)
    try:
        async with container.session_factory.begin() as session:
            await seed_demo_data(session)
        app = create_app(settings)
        app.state.container = container
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            steps = [
                {
                    "step_id": 1,
                    "goal": "查订单",
                    "tool_name": "get_order",
                    "arguments": {"order_id": "ORD10001"},
                },
                {
                    "step_id": 2,
                    "goal": "查物流",
                    "tool_name": "track_shipment",
                    "arguments": {"order_id": "ORD10001"},
                },
            ]
            for check_inventory, expected in [
                (False, "execute_tools"),
                (True, "execute_multi_agent"),
            ]:
                query = "查一下 ORD10001 的物流"
                if check_inventory:
                    query += "，顺便查 SKU-HEADSET 还有多少库存"
                    steps.append(
                        {
                            "step_id": 3,
                            "goal": "查库存",
                            "tool_name": "check_inventory",
                            "arguments": {"sku": "SKU-HEADSET"},
                        }
                    )
                model.calls.clear()
                model.canned = {
                    "已有上下文摘要：": json.dumps({"steps": steps}),
                    "策略：agent": '{"answer":"已查询。","citation_chunk_ids":[]}',
                    "回答：已查询。": '{"supported":true}',
                }
                response = await client.post(
                    "/api/v1/chat/stream", json={"user_id": "u_demo", "message": query}
                )
                assert response.status_code == 200
                events = [
                    json.loads(line.removeprefix("data: "))
                    for line in response.text.splitlines()
                    if line.startswith("data: ")
                ]
                nodes = [event["node"] for event in events if event["event"] == "node"]
                assert nodes.index("coordinate_agent") < nodes.index(expected)
                assert "handle_aftersales" not in nodes
                assert {"execute_tools", "execute_multi_agent"}.intersection(nodes) == {expected}
                generation_prompt = next(
                    call[-1]["content"]
                    for call in model.calls
                    if "策略：agent" in call[-1]["content"]
                )
                assert "SF1234567890" in generation_prompt
                assert ('"name": "check_inventory"' in generation_prompt) == check_inventory
                if check_inventory:
                    assert '"inventory": 42' in generation_prompt
    finally:
        await container.aclose()
