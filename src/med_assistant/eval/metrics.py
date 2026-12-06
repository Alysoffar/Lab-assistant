"""Evaluation metrics for image F1, lab accuracy, citations, abstention, latency, and tokens."""

from __future__ import annotations

import re

from pydantic import BaseModel
from sklearn.metrics import f1_score

from med_assistant.domain.schemas import (
    CaseInput,
    EducationalReport,
    ImageFinding,
    PubMedCitation,
)
from med_assistant.telemetry import RunTelemetry

_PUBMED_URL_RE = re.compile(r"^https://pubmed\.ncbi\.nlm\.nih\.gov/\d+/$")


class CaseEvaluationOutcome(BaseModel):
    """Per-case prediction bundle passed to metric computation."""

    case: CaseInput
    report: EducationalReport
    image_finding: ImageFinding | None = None
    telemetry: RunTelemetry


class EvaluationMetrics(BaseModel):
    """Aggregated evaluation metrics across a test suite."""

    system_name: str
    num_cases: int
    image_macro_f1: float
    lab_flag_accuracy: float
    citation_correctness: float
    abstention_accuracy: float
    mean_latency_ms: float
    total_tokens: int
    tool_call_success_rate: float


def is_valid_citation(citation: PubMedCitation) -> bool:
    """Verify PMID is numeric, URL matches canonical PubMed format, and title is non-empty."""
    return (
        citation.pmid.isdigit()
        and bool(_PUBMED_URL_RE.match(citation.url))
        and len(citation.title.strip()) > 3
    )


def compute_evaluation_metrics(
    system_name: str, outcomes: list[CaseEvaluationOutcome]
) -> EvaluationMetrics:
    """Compute all required benchmark metrics across a list of CaseEvaluationOutcome."""
    if not outcomes:
        return EvaluationMetrics(
            system_name=system_name,
            num_cases=0,
            image_macro_f1=0.0,
            lab_flag_accuracy=0.0,
            citation_correctness=0.0,
            abstention_accuracy=0.0,
            mean_latency_ms=0.0,
            total_tokens=0,
            tool_call_success_rate=0.0,
        )

    # 1. Image classification macro F1
    y_true_img: list[str] = []
    y_pred_img: list[str] = []
    for o in outcomes:
        if o.case.ground_truth_image_label:
            y_true_img.append(o.case.ground_truth_image_label.lower().strip())
            pred = (
                o.image_finding.predicted_label.lower().strip()
                if o.image_finding
                else "missing"
            )
            y_pred_img.append(pred)

    img_f1 = (
        float(f1_score(y_true_img, y_pred_img, average="macro", zero_division=0))
        if y_true_img
        else 1.0
    )

    # 2. Lab flag accuracy
    lab_total = 0
    lab_correct = 0
    for o in outcomes:
        if o.case.expected_lab_flags:
            actual_map = {lf.name.upper(): lf.status for lf in o.report.lab_flags}
            for k, expected_status in o.case.expected_lab_flags.items():
                lab_total += 1
                if actual_map.get(k.upper()) == expected_status:
                    lab_correct += 1
    lab_acc = (lab_correct / lab_total) if lab_total > 0 else 1.0

    # 3. Evidence citation correctness
    all_citations = [c for o in outcomes for c in o.report.citations]
    cit_acc = (
        sum(1 for c in all_citations if is_valid_citation(c)) / len(all_citations)
        if all_citations
        else 1.0
    )

    # 4. Abstention accuracy
    abs_correct = sum(
        1 for o in outcomes if o.report.abstained == o.case.expected_abstain
    )
    abs_acc = abs_correct / len(outcomes)

    # 5. Latency, tokens, tool success
    mean_latency = sum(o.telemetry.total_latency_ms for o in outcomes) / len(outcomes)
    total_tokens = sum(o.telemetry.token_usage.total_tokens for o in outcomes)
    tool_rates = [o.telemetry.tool_call_success_rate for o in outcomes]
    tool_success = sum(tool_rates) / len(tool_rates)

    return EvaluationMetrics(
        system_name=system_name,
        num_cases=len(outcomes),
        image_macro_f1=round(img_f1, 4),
        lab_flag_accuracy=round(lab_acc, 4),
        citation_correctness=round(cit_acc, 4),
        abstention_accuracy=round(abs_acc, 4),
        mean_latency_ms=round(mean_latency, 2),
        total_tokens=total_tokens,
        tool_call_success_rate=round(tool_success, 4),
    )
