"""Single-agent baseline for fair benchmark comparison against the multi-agent graph."""

from __future__ import annotations

from pathlib import Path

from med_assistant.config import Settings
from med_assistant.domain.policies import EDUCATIONAL_DISCLAIMER
from med_assistant.domain.schemas import (
    CaseInput,
    EducationalReport,
    ImageFinding,
    LabFlagResult,
    PubMedCitation,
)
from med_assistant.providers.cache import ResponseCache
from med_assistant.providers.factory import ProviderFactory
from med_assistant.telemetry import RunTelemetry, measure_latency
from med_assistant.tools.lab_calculator import evaluate_lab_panels
from med_assistant.tools.pubmed_client import search_pubmed_evidence
from med_assistant.tools.vision_analyzer import analyze_medical_image


def run_single_agent_baseline(
    case: CaseInput,
    settings: Settings,
    provider_factory: ProviderFactory | None = None,
    cache: ResponseCache | None = None,
) -> tuple[EducationalReport, ImageFinding | None, RunTelemetry]:
    """Execute a single-pass baseline without multi-agent routing or verification loops."""
    telemetry = RunTelemetry(case_id=case.case_id)
    factory = provider_factory or ProviderFactory(settings, cache=cache)
    image_finding: ImageFinding | None = None
    lab_flags: list[LabFlagResult] = []
    citations: list[PubMedCitation] = []

    if case.image_path and Path(case.image_path).exists():
        with measure_latency() as elapsed:
            try:
                image_finding, usage = analyze_medical_image(
                    image_path=case.image_path,
                    modality=case.image_modality,
                    provider_factory=factory,
                    cache_dir=settings.cache_dir,
                    force_local_cnn=settings.prefer_local,
                )
                telemetry.add_tokens(usage)
                telemetry.record_provider(image_finding.provider_used)
                telemetry.record_tool_call("analyze_medical_image", True, elapsed[0])
            except Exception as exc:  # noqa: BLE001
                telemetry.record_tool_call("analyze_medical_image", False, elapsed[0], str(exc))

    if case.lab_values:
        with measure_latency() as elapsed:
            try:
                lab_flags = evaluate_lab_panels(
                    case.lab_values, reference_ranges_path=settings.reference_ranges_path
                )
                telemetry.record_tool_call("evaluate_lab_panels", True, elapsed[0])
            except Exception as exc:  # noqa: BLE001
                telemetry.record_tool_call("evaluate_lab_panels", False, elapsed[0], str(exc))

    query_parts = []
    if image_finding:
        query_parts.append(image_finding.predicted_label.replace("_", " "))
    if case.symptom_text:
        query_parts.extend(case.symptom_text.split()[:3])
    if query_parts:
        with measure_latency() as elapsed:
            try:
                citations = search_pubmed_evidence(
                    " ".join(query_parts),
                    max_results=2,
                    ncbi_api_key=settings.ncbi_api_key.get_secret_value()
                    if settings.ncbi_api_key
                    else None,
                    rate_limit_per_sec=settings.pubmed_rate_limit_per_sec,
                    timeout_s=settings.request_timeout_s,
                    cache=cache,
                )
                telemetry.record_tool_call("search_pubmed_evidence", True, elapsed[0])
            except Exception as exc:  # noqa: BLE001
                telemetry.record_tool_call("search_pubmed_evidence", False, elapsed[0], str(exc))

    # Single-agent baseline does not perform verification-loop abstention
    summary, usage, prov = factory.generate_text_with_fallback(
        "Summarize these educational medical inputs in 2-3 sentences without diagnosing.",
        f"Image: {image_finding.predicted_label if image_finding else 'none'}; "
        f"Symptoms: {case.symptom_text or 'none'}; Labs: {len(lab_flags)} items.",
    )
    telemetry.add_tokens(usage)
    telemetry.record_provider(prov)
    telemetry.finalize()

    report = EducationalReport(
        case_id=case.case_id,
        is_synthetic=case.is_synthetic,
        synthetic_label=case.synthetic_label,
        abstained=False,
        abstention_reasons=[],
        summary=summary,
        image_section=image_finding.predicted_label if image_finding else "None",
        clinical_section=case.symptom_text or "None",
        lab_section="; ".join(lf.explanation for lf in lab_flags) or "None",
        evidence_section="\n".join(f"- PMID {c.pmid}: {c.title}" for c in citations) or "None",
        uncertainty_section="Single-agent baseline (no cross-modal verification loop).",
        citations=citations,
        lab_flags=lab_flags,
        disclaimer=EDUCATIONAL_DISCLAIMER,
    )
    return report, image_finding, telemetry
