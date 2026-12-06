"""Orchestrator agent: inspects modalities, plans execution via LLM/fallback, and initializes state."""

from __future__ import annotations

from pathlib import Path

from med_assistant.domain.schemas import Modality
from med_assistant.graph.state import MedAssistantState
from med_assistant.providers.factory import ProviderFactory
from med_assistant.telemetry import measure_latency


def orchestrator_node(
    state: MedAssistantState,
    provider_factory: ProviderFactory | None = None,
) -> dict:
    """Inspect available inputs, generate task routing plan, and initialize state."""
    telemetry = state["telemetry"]
    with measure_latency() as elapsed:
        case = state["case_input"]
        modalities: list[Modality] = []

        if case.image_path and Path(case.image_path).exists():
            modalities.append(Modality.IMAGE)
        if case.symptom_text and case.symptom_text.strip():
            modalities.append(Modality.SYMPTOMS)
        if case.lab_values:
            modalities.append(Modality.LABS)
        if case.pdf_path and Path(case.pdf_path).exists():
            modalities.append(Modality.PDF)

        plan_note = "deterministic modality routing"
        if provider_factory is not None and modalities:
            try:
                plan_text, usage, prov = provider_factory.generate_text_with_fallback(
                    "You are an orchestrator planning which medical assistant sub-agents to invoke in 1 short sentence.",
                    f"Case {case.case_id} has modalities: {[m.value for m in modalities]}.",
                )
                telemetry.add_tokens(usage)
                telemetry.record_provider(prov)
                plan_note = f"{prov} plan: {plan_text[:100].strip()}"
            except Exception:  # noqa: BLE001
                pass

        trace_msg = (
            f"[Orchestrator] Case '{case.case_id}' | Synthetic={case.is_synthetic} | "
            f"Active modalities={[m.value for m in modalities]} | {plan_note}"
        )

    telemetry.node_latencies_ms["orchestrator"] = (
        telemetry.node_latencies_ms.get("orchestrator", 0.0) + elapsed[0]
    )

    return {
        "active_modalities": modalities,
        "loop_count": state.get("loop_count", 0),
        "extracted_pdf_labs": [],
        "lab_flags": [],
        "citations": [],
        "trace_log": [trace_msg],
    }
