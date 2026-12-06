"""Image Analysis Agent: runs VLM or local PyTorch CNN + Grad-CAM with re-inspection support."""

from __future__ import annotations

from med_assistant.config import Settings
from med_assistant.domain.schemas import Modality
from med_assistant.graph.state import MedAssistantState
from med_assistant.providers.factory import ProviderFactory
from med_assistant.telemetry import measure_latency
from med_assistant.tools.vision_analyzer import analyze_medical_image


def image_agent_node(
    state: MedAssistantState,
    settings: Settings,
    provider_factory: ProviderFactory,
) -> dict:
    """Analyze medical image if present; supports targeted re-analysis pass on verification retry."""
    case = state["case_input"]
    telemetry = state["telemetry"]
    modalities = state.get("active_modalities", [])

    if Modality.IMAGE not in modalities or not case.image_path:
        return {"trace_log": ["[ImageAgent] Skipped (no image modality)."]}

    prev_finding = state.get("image_finding")
    pass_number = (prev_finding.pass_number + 1) if prev_finding is not None else 1
    verification = state.get("verification")
    refined_prompt = verification.refined_image_prompt if verification else None

    with measure_latency() as elapsed:
        try:
            finding, usage = analyze_medical_image(
                image_path=case.image_path,
                modality=case.image_modality,
                provider_factory=provider_factory,
                custom_prompt=refined_prompt,
                pass_number=pass_number,
                cache_dir=settings.cache_dir,
                force_local_cnn=settings.prefer_local,
            )
            telemetry.add_tokens(usage)
            telemetry.record_provider(finding.provider_used)
            telemetry.record_tool_call("analyze_medical_image", True, elapsed[0])
            trace_msg = (
                f"[ImageAgent] Pass #{pass_number}: label='{finding.predicted_label}' "
                f"(conf={finding.confidence:.2f}, provider={finding.provider_used})"
            )
            telemetry.node_latencies_ms["image_agent"] = (
                telemetry.node_latencies_ms.get("image_agent", 0.0) + elapsed[0]
            )
            return {"image_finding": finding, "trace_log": [trace_msg]}
        except Exception as exc:  # noqa: BLE001
            telemetry.record_tool_call("analyze_medical_image", False, elapsed[0], str(exc))
            return {
                "errors": [f"ImageAgent error: {exc}"],
                "trace_log": [f"[ImageAgent] Failed: {exc}"],
            }
