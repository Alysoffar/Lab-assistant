"""Verification Agent: cross-checks modalities with validation functions + LLM and controls loops."""

from __future__ import annotations

from med_assistant.domain.policies import (
    detect_modality_conflicts,
    evaluate_abstention_policy,
)
from med_assistant.domain.schemas import (
    Modality,
    VerificationDecision,
    VerificationResult,
)
from med_assistant.graph.state import MedAssistantState
from med_assistant.providers.factory import ProviderFactory
from med_assistant.telemetry import measure_latency


def verification_agent_node(
    state: MedAssistantState,
    provider_factory: ProviderFactory | None = None,
) -> dict:
    """Cross-check image, clinical, lab, and literature findings; route retry or abstention."""
    telemetry = state["telemetry"]
    active_modalities = state.get("active_modalities", [])
    image_finding = state.get("image_finding")
    clinical_summary = state.get("clinical_summary")
    lab_flags = state.get("lab_flags", [])
    citations = state.get("citations", [])
    loop_count = state.get("loop_count", 0)
    max_loops = state.get("max_loops", 2)

    with measure_latency() as elapsed:
        conflicts = detect_modality_conflicts(image_finding, clinical_summary, lab_flags)

        # If conflicts exist and we have retry budget + an image modality, request second pass
        if conflicts and loop_count < max_loops and Modality.IMAGE in active_modalities:
            new_loop = loop_count + 1
            sym_str = ", ".join(clinical_summary.symptoms) if clinical_summary else "none"
            refined_img_prompt = (
                f"Re-inspect this {state['case_input'].image_modality.value} image carefully. "
                f"Previous pass reported '{image_finding.predicted_label if image_finding else 'unknown'}', "
                f"which conflicted with clinical symptoms ({sym_str}) or lab flags. "
                "Check for subtle focal opacities, infiltrates, or cellular atypia."
            )
            refined_pubmed = " ".join(
                filter(
                    None,
                    [
                        state["case_input"].image_modality.value.replace("_", " "),
                        sym_str if sym_str != "none" else "",
                        "differential",
                    ],
                )
            )
            verification = VerificationResult(
                decision=VerificationDecision.RETRY_IMAGE_AND_RESEARCH,
                conflicts=conflicts,
                uncertainty_reasons=conflicts,
                refined_image_prompt=refined_img_prompt,
                refined_pubmed_query=refined_pubmed.strip(),
                confidence_score=image_finding.confidence if image_finding else 0.0,
            )
            telemetry.node_latencies_ms["verification_agent"] = (
                telemetry.node_latencies_ms.get("verification_agent", 0.0) + elapsed[0]
            )
            return {
                "verification": verification,
                "loop_count": new_loop,
                "trace_log": [
                    f"[VerificationAgent] Conflict detected (loop {new_loop}/{max_loops}) -> "
                    f"RETRY_IMAGE_AND_RESEARCH: {conflicts[0]}"
                ],
            }

        should_abstain, abstention_reasons = evaluate_abstention_policy(
            active_modalities=active_modalities,
            image_finding=image_finding,
            clinical_summary=clinical_summary,
            lab_flags=lab_flags,
            citations=citations,
            conflicts=conflicts,
            loop_count=loop_count,
            max_loops=max_loops,
        )

        llm_uncertainty_note: str | None = None
        if provider_factory is not None and (conflicts or should_abstain):
            try:
                note, usage, prov = provider_factory.generate_text_with_fallback(
                    "Briefly summarize the cross-modal uncertainty in 1 educational sentence without diagnosing.",
                    f"Conflicts: {conflicts}; Abstain reasons: {abstention_reasons}",
                )
                telemetry.add_tokens(usage)
                telemetry.record_provider(prov)
                llm_uncertainty_note = note.strip()[:200]
            except Exception:  # noqa: BLE001
                pass

        if should_abstain:
            reasons = list(abstention_reasons)
            if llm_uncertainty_note:
                reasons.append(f"Verifier note: {llm_uncertainty_note}")
            verification = VerificationResult(
                decision=VerificationDecision.ABSTAIN,
                conflicts=conflicts,
                uncertainty_reasons=reasons,
                confidence_score=image_finding.confidence if image_finding else 0.0,
            )
            trace_msg = f"[VerificationAgent] ABSTAIN triggered: {abstention_reasons[0]}"
        else:
            uncertainty_notes = list(conflicts)
            if not citations:
                uncertainty_notes.append("No PubMed citations retrieved for this query.")
            verification = VerificationResult(
                decision=VerificationDecision.PASS,
                conflicts=conflicts,
                uncertainty_reasons=uncertainty_notes,
                confidence_score=image_finding.confidence if image_finding else 0.8,
            )
            trace_msg = "[VerificationAgent] PASS -> Proceeding to ReportAgent."

    telemetry.node_latencies_ms["verification_agent"] = (
        telemetry.node_latencies_ms.get("verification_agent", 0.0) + elapsed[0]
    )
    return {"verification": verification, "trace_log": [trace_msg]}
