"""LangGraph state machine that wires the agent nodes together."""

from __future__ import annotations

from functools import partial

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.aftersales.chat import AftersaleChat
from app.agents.nodes.coordination import coordinate_agent, execute_multi_agent, execution_node
from app.agents.nodes.executor import executor_node
from app.agents.nodes.faithfulness import faithfulness_node
from app.agents.nodes.generate import generate_node, refuse_node
from app.agents.nodes.guardrail import guardrail_node
from app.agents.nodes.intent import IntentClassifier
from app.agents.nodes.memory import memory_node
from app.agents.nodes.planner import Planner
from app.agents.nodes.retrieval import retrieval_node
from app.agents.nodes.router import intent_node, router_node
from app.agents.state import AgentState
from app.config.settings import Settings
from app.core.enums import RetrievalStrategy
from app.guardrails.hallucination import FaithfulnessChecker
from app.memory.summarizer import ConversationSummarizer
from app.providers.base import LLMProvider
from app.retrieval.adaptive import AdaptiveRouter
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.query_rewrite import QueryRewriter
from app.retrieval.reranker import DocumentReranker
from app.retrieval.self_rag import SelfRAGLoop
from app.tools.registry import ToolRegistry


def _route_after_complexity(state: AgentState) -> str:
    strategy = state.get("strategy") or RetrievalStrategy.SINGLE
    mapping = {
        RetrievalStrategy.DIRECT: "generate_answer",
        RetrievalStrategy.REFUSE: "refuse_answer",
        RetrievalStrategy.SINGLE: "retrieve_docs",
        RetrievalStrategy.MULTI: "retrieve_docs",
        RetrievalStrategy.AGENT: "coordinate_agent",
    }
    return mapping[strategy]


def build_graph(
    *,
    llm: LLMProvider,
    settings: Settings,
    retriever: HybridRetriever,
    reranker: DocumentReranker,
    registry: ToolRegistry,
    aftersales: AftersaleChat | None = None,
) -> CompiledStateGraph:
    classifier = IntentClassifier(llm)
    adaptive = AdaptiveRouter(llm)
    rewriter = QueryRewriter(llm)
    self_rag = SelfRAGLoop(retriever, reranker, rewriter, llm, settings)
    planner = Planner(llm, registry)
    checker = FaithfulnessChecker(llm)
    summarizer = ConversationSummarizer(llm)

    graph = StateGraph(AgentState)
    graph.add_node("apply_guardrail", guardrail_node)
    graph.add_node("classify_intent", partial(intent_node, classifier=classifier))
    graph.add_node(
        "route_complexity",
        partial(router_node, router=adaptive, aftersales_enabled=aftersales is not None),
    )
    graph.add_node(
        "retrieve_docs",
        partial(
            retrieval_node,
            retriever=retriever,
            reranker=reranker,
            rewriter=rewriter,
            self_rag=self_rag,
            settings=settings,
        ),
    )
    graph.add_node("coordinate_agent", partial(coordinate_agent, planner=planner))
    graph.add_node("execute_tools", partial(executor_node, registry=registry, settings=settings))
    graph.add_node(
        "execute_multi_agent",
        partial(execute_multi_agent, registry=registry, settings=settings),
    )
    graph.add_node("generate_answer", partial(generate_node, llm=llm))
    graph.add_node("refuse_answer", refuse_node)
    graph.add_node("check_faithfulness", partial(faithfulness_node, checker=checker, llm=llm))
    graph.add_node("compact_memory", partial(memory_node, settings=settings, summarizer=summarizer))

    def _after_guardrail(state: AgentState) -> str:
        return "refuse_answer" if state.get("refused") else "classify_intent"

    graph.add_edge(START, "apply_guardrail")
    graph.add_conditional_edges(
        "apply_guardrail",
        _after_guardrail,
        {"refuse_answer": "refuse_answer", "classify_intent": "classify_intent"},
    )
    graph.add_edge("classify_intent", "route_complexity")
    agent_destinations = ["execute_tools", "execute_multi_agent"]
    if aftersales is not None:
        workflow_chat = aftersales

        async def handle_aftersales(state: AgentState) -> dict:
            turn = state.get("aftersale_turn")
            assert turn is not None
            return await workflow_chat.reply(
                turn, user_id=state["user_id"], session_id=state["session_id"]
            )

        graph.add_node("handle_aftersales", handle_aftersales)
        graph.add_edge("handle_aftersales", "compact_memory")
        agent_destinations.append("handle_aftersales")
    graph.add_conditional_edges(
        "route_complexity",
        _route_after_complexity,
        ["generate_answer", "refuse_answer", "retrieve_docs", "coordinate_agent"],
    )
    graph.add_conditional_edges(
        "coordinate_agent", partial(execution_node, settings=settings), agent_destinations
    )
    graph.add_edge("retrieve_docs", "generate_answer")
    graph.add_edge("execute_tools", "generate_answer")
    graph.add_edge("execute_multi_agent", "generate_answer")
    graph.add_edge("generate_answer", "check_faithfulness")
    graph.add_edge("refuse_answer", "compact_memory")
    graph.add_edge("check_faithfulness", "compact_memory")
    graph.add_edge("compact_memory", END)
    return graph.compile()
