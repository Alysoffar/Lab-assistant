"""LangGraph state machine with conditional routing and bounded verification loops."""

from __future__ import annotations

from functools import partial

from langgraph.graph import END, START, StateGraph

from med_assistant.agents.clinical_agent import clinical_agent_node
from med_assistant.agents.image_agent import image_agent_node
from med_assistant.agents.lab_agent import lab_agent_node
from med_assistant.agents.orchestrator import orchestrator_node
from med_assistant.agents.report_agent import report_agent_node
from med_assistant.agents.research_agent import research_agent_node
from med_assistant.agents.verification_agent import verification_agent_node
from med_assistant.config import Settings
from med_assistant.domain.schemas import CaseInput, VerificationDecision
from med_assistant.graph.state import MedAssistantState
from med_assistant.providers.cache import ResponseCache
from med_assistant.providers.factory import ProviderFactory
from med_assistant.telemetry import RunTelemetry


def _route_after_image(state: MedAssistantState) -> str:
    """On initial pass (loop_count == 0) proceed to clinical_agent; on retry go to research_agent."""
    if state.get("loop_count", 0) > 0:
        return "research_agent"
    return "clinical_agent"


def _route_after_verification(state: MedAssistantState) -> str:
    """Route back to image_agent for targeted re-analysis or forward to report_agent."""
    verification = state.get("verification")
    if (
        verification is not None
        and verification.decision == VerificationDecision.RETRY_IMAGE_AND_RESEARCH
    ):
        return "image_agent"
    return "report_agent"


def build_med_assistant_graph(
    settings: Settings,
    provider_factory: ProviderFactory | None = None,
    cache: ResponseCache | None = None,
):
    """Construct and compile the bounded multi-agent LangGraph workflow."""
    cache_obj = cache or ResponseCache(settings.cache_dir, enabled=settings.use_cache)
    factory = provider_factory or ProviderFactory(settings, cache=cache_obj)

    graph = StateGraph(MedAssistantState)

    graph.add_node(
        "orchestrator",
        partial(orchestrator_node, provider_factory=factory),
    )
    graph.add_node(
        "image_agent",
        partial(image_agent_node, settings=settings, provider_factory=factory),
    )
    graph.add_node(
        "clinical_agent",
        partial(clinical_agent_node, provider_factory=factory),
    )
    graph.add_node(
        "lab_agent",
        partial(lab_agent_node, settings=settings),
    )
    graph.add_node(
        "research_agent",
        partial(research_agent_node, settings=settings, cache=cache_obj),
    )
    graph.add_node(
        "verification_agent",
        partial(verification_agent_node, provider_factory=factory),
    )
    graph.add_node(
        "report_agent",
        partial(report_agent_node, provider_factory=factory),
    )

    graph.add_edge(START, "orchestrator")
    graph.add_edge("orchestrator", "image_agent")
    graph.add_conditional_edges(
        "image_agent",
        _route_after_image,
        {
            "clinical_agent": "clinical_agent",
            "research_agent": "research_agent",
        },
    )
    graph.add_edge("clinical_agent", "lab_agent")
    graph.add_edge("lab_agent", "research_agent")
    graph.add_edge("research_agent", "verification_agent")
    graph.add_conditional_edges(
        "verification_agent",
        _route_after_verification,
        {
            "image_agent": "image_agent",
            "report_agent": "report_agent",
        },
    )
    graph.add_edge("report_agent", END)

    return graph.compile()


def run_multi_agent_case(
    case: CaseInput,
    settings: Settings,
    provider_factory: ProviderFactory | None = None,
    cache: ResponseCache | None = None,
) -> MedAssistantState:
    """Run a single CaseInput end-to-end through the compiled LangGraph workflow."""
    compiled = build_med_assistant_graph(
        settings=settings, provider_factory=provider_factory, cache=cache
    )
    telemetry = RunTelemetry(case_id=case.case_id)
    initial_state: MedAssistantState = {
        "case_input": case,
        "loop_count": 0,
        "max_loops": settings.max_verification_loops,
        "trace_log": [],
        "errors": [],
        "telemetry": telemetry,
    }
    return compiled.invoke(initial_state)
