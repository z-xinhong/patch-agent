"""Intent and complexity routing nodes."""

from __future__ import annotations

import time

from app.aftersales.chat import match_turn
from app.agents.nodes.intent import IntentClassifier
from app.agents.state import AgentState
from app.core.enums import IntentLabel, QueryComplexity, RetrievalStrategy
from app.retrieval.adaptive import AdaptiveRouter
from app.schemas.agent import ComplexityResult
from app.schemas.common import LatencyBreakdown


def _latency(state: AgentState) -> LatencyBreakdown:
    return state.get("latency") or LatencyBreakdown()


async def intent_node(state: AgentState, classifier: IntentClassifier) -> dict:
    started = time.perf_counter()
    intent = await classifier.classify(state["user_query"])
    latency = _latency(state)
    latency.intent_ms = (time.perf_counter() - started) * 1000
    return {"intent": intent, "latency": latency}


async def router_node(
    state: AgentState, router: AdaptiveRouter, *, aftersales_enabled: bool = False
) -> dict:
    started = time.perf_counter()
    intent = state["intent"]
    assert intent is not None
    aftersale_turn = (
        match_turn(state["user_query"], state.get("messages") or [], state.get("confirm_action_id"))
        if aftersales_enabled
        else None
    )
    if (
        aftersale_turn
        and aftersale_turn.kind == "start"
        and intent.label == IntentLabel.OUT_OF_SCOPE
    ):
        aftersale_turn = None
    complexity = (
        ComplexityResult(
            complexity=QueryComplexity.TOOL_REQUIRED,
            strategy=RetrievalStrategy.AGENT,
            confidence=1.0,
            rationale="aftersales_workflow" if aftersale_turn else "confirmed_action",
        )
        if state.get("confirmed_action") or aftersale_turn
        else await router.route(state["user_query"], intent)
    )
    latency = _latency(state)
    latency.routing_ms = (time.perf_counter() - started) * 1000
    return {
        "complexity": complexity,
        "strategy": complexity.strategy,
        "query_complexity": complexity.complexity,
        "aftersale_turn": aftersale_turn,
        "latency": latency,
    }
