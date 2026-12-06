"""Report Agent: synthesizes educational assessment or structured abstention report."""

from __future__ import annotations

from med_assistant.domain.policies import EDUCATIONAL_DISCLAIMER, SYNTHETIC_CASE_NOTICE
from med_assistant.domain.schemas import (
    EducationalReport,
    VerificationDecision,
)
from med_assistant.graph.state import MedAssistantState
from med_assistant.providers.factory import ProviderFactory
from med_assistant.telemetry import measure_latency


def report_agent_node(
    state: MedAssistantState,
    provider_factory: ProviderFactory,
) -> dict:
    """Generate the final EducationalReport (full assessment or Abstention Report)."""
    case = state["case_input"]
    telemetry = state["telemetry"]
    verification = state.get("verification")
    image_finding = state.get("image_finding")
    clinical = state.get("clinical_summary")
    lab_flags = state.get("lab_flags", [])
    citations = state.get("citations", [])

    abstained = (
        verification is not None and verification.decision == VerificationDecision.ABSTAIN
    )
    abstention_reasons = verification.uncertainty_reasons if (verification and abstained) else []

    with measure_latency() as elapsed:
        image_section = (
            f"Label: {image_finding.predicted_label} (confidence={image_finding.confidence:.2f}, "
            f"pass #{image_finding.pass_number}, provider={image_finding.provider_used}). "
            f"{image_finding.gradcam_note}"
            if image_finding
            else "No medical image provided."
        )

        clinical_section = (
            f"Symptoms: {', '.join(clinical.symptoms) or 'None detected'}; "
            f"Duration: {clinical.duration or 'unspecified'}; "
            f"Severity: {clinical.severity or 'unspecified'}."
            if clinical
            else "No symptom text or PDF clinical notes provided."
        )

        lab_section = (
            "; ".join(lf.explanation for lf in lab_flags)
            if lab_flags
            else "No laboratory values provided."
        )

        evidence_section = (
            "\n".join(f"- PMID {c.pmid}: {c.title} ({c.url})" for c in citations)
            if citations
            else "No PubMed articles retrieved."
        )

        uncertainty_notes = verification.uncertainty_reasons if verification else []
        uncertainty_section = (
            "; ".join(uncertainty_notes)
            if uncertainty_notes
            else "No major cross-modal conflicts detected."
        )

        if abstained:
            summary = (
                f"ABSTENTION NOTICE for case '{case.case_id}': The assistant abstained from producing "
                "a preliminary educational interpretation due to insufficient or conflicting evidence: "
                + " ".join(abstention_reasons)
            )
        else:
            system_prompt = (
                "You are an educational medical assistant. Summarize the multimodal findings clearly "
                "in 3-4 sentences for educational purposes. Explicitly state uncertainty and NEVER "
                "claim a clinical diagnosis."
            )
            user_prompt = (
                f"Case: {case.title} ({case.synthetic_label})\n"
                f"Image: {image_section}\n"
                f"Clinical: {clinical_section}\n"
                f"Labs: {lab_section}\n"
                f"Uncertainty: {uncertainty_section}"
            )
            try:
                summary, usage, provider_name = provider_factory.generate_text_with_fallback(
                    system_prompt, user_prompt
                )
                telemetry.add_tokens(usage)
                telemetry.record_provider(provider_name)
            except Exception:  # noqa: BLE001
                summary = (
                    f"Educational summary for '{case.title}': {image_section} | "
                    f"{clinical_section} | {lab_section}"
                )

        report = EducationalReport(
            case_id=case.case_id,
            is_synthetic=case.is_synthetic,
            synthetic_label=f"{case.synthetic_label} | {SYNTHETIC_CASE_NOTICE}",
            abstained=abstained,
            abstention_reasons=abstention_reasons,
            summary=summary,
            image_section=image_section,
            clinical_section=clinical_section,
            lab_section=lab_section,
            evidence_section=evidence_section,
            uncertainty_section=uncertainty_section,
            citations=citations,
            lab_flags=lab_flags,
            disclaimer=EDUCATIONAL_DISCLAIMER,
        )

    telemetry.node_latencies_ms["report_agent"] = (
        telemetry.node_latencies_ms.get("report_agent", 0.0) + elapsed[0]
    )
    telemetry.finalize()
    return {
        "report": report,
        "trace_log": [f"[ReportAgent] Generated {'ABSTENTION' if abstained else 'EDUCATIONAL'} report."],
    }
