"""Evaluation dataset loaders, metrics, and multi-agent vs. baseline benchmark."""

from med_assistant.eval.benchmark import BenchmarkSummary, run_benchmark
from med_assistant.eval.dataset_loader import (
    ensure_synthetic_sample_images,
    load_synthetic_cases,
)
from med_assistant.eval.metrics import EvaluationMetrics, compute_evaluation_metrics

__all__ = [
    "BenchmarkSummary",
    "EvaluationMetrics",
    "compute_evaluation_metrics",
    "ensure_synthetic_sample_images",
    "load_synthetic_cases",
    "run_benchmark",
]
