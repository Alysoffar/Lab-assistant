"""Benchmark runner comparing the Multi-Agent LangGraph system vs. Single-Agent Baseline."""

from __future__ import annotations

from pydantic import BaseModel

from med_assistant.agents.baseline_agent import run_single_agent_baseline
from med_assistant.config import Settings
from med_assistant.domain.schemas import CaseInput
from med_assistant.eval.dataset_loader import load_synthetic_cases
from med_assistant.eval.metrics import (
    CaseEvaluationOutcome,
    EvaluationMetrics,
    compute_evaluation_metrics,
)
from med_assistant.graph.workflow import run_multi_agent_case
from med_assistant.providers.cache import ResponseCache
from med_assistant.providers.factory import ProviderFactory


class BenchmarkSummary(BaseModel):
    """Side-by-side comparison of Multi-Agent vs. Single-Agent Baseline."""

    multi_agent: EvaluationMetrics
    single_agent_baseline: EvaluationMetrics


def run_benchmark(
    settings: Settings,
    cases: list[CaseInput] | None = None,
    provider_factory: ProviderFactory | None = None,
    cache: ResponseCache | None = None,
) -> BenchmarkSummary:
    """Run both Multi-Agent LangGraph and Single-Agent Baseline on the same test cases."""
    test_cases = cases if cases is not None else load_synthetic_cases()
    cache_obj = cache or ResponseCache(settings.cache_dir, enabled=settings.use_cache)
    factory = provider_factory or ProviderFactory(settings, cache=cache_obj)

    multi_outcomes: list[CaseEvaluationOutcome] = []
    baseline_outcomes: list[CaseEvaluationOutcome] = []

    for case in test_cases:
        state = run_multi_agent_case(
            case=case, settings=settings, provider_factory=factory, cache=cache_obj
        )
        assert state.get("report") is not None
        multi_outcomes.append(
            CaseEvaluationOutcome(
                case=case,
                report=state["report"],
                image_finding=state.get("image_finding"),
                telemetry=state["telemetry"],
            )
        )

        b_report, b_img, b_tel = run_single_agent_baseline(
            case=case, settings=settings, provider_factory=factory, cache=cache_obj
        )
        baseline_outcomes.append(
            CaseEvaluationOutcome(
                case=case,
                report=b_report,
                image_finding=b_img,
                telemetry=b_tel,
            )
        )

    return BenchmarkSummary(
        multi_agent=compute_evaluation_metrics("Multi-Agent (LangGraph)", multi_outcomes),
        single_agent_baseline=compute_evaluation_metrics(
            "Single-Agent Baseline", baseline_outcomes
        ),
    )
