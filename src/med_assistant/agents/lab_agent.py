"""Laboratory Analysis Agent: evaluates lab panels using deterministic reference ranges."""

from __future__ import annotations

from med_assistant.config import Settings
from med_assistant.graph.state import MedAssistantState
from med_assistant.telemetry import measure_latency
from med_assistant.tools.lab_calculator import evaluate_lab_panels


def lab_agent_node(state: MedAssistantState, settings: Settings) -> dict:
    """Evaluate all supplied and PDF-extracted lab values."""
    case = state["case_input"]
    telemetry = state["telemetry"]
    combined_labs = list(case.lab_values) + list(state.get("extracted_pdf_labs", []))

    if not combined_labs:
        return {"lab_flags": [], "trace_log": ["[LabAgent] Skipped (no lab values provided)."]}

    with measure_latency() as elapsed:
        try:
            flags = evaluate_lab_panels(
                combined_labs, reference_ranges_path=settings.reference_ranges_path
            )
            telemetry.record_tool_call("evaluate_lab_panels", True, elapsed[0])
            abnormal_count = sum(1 for f in flags if f.status.value in {"LOW", "HIGH", "CRITICAL"})
            trace_msg = (
                f"[LabAgent] Evaluated {len(flags)} lab parameter(s); {abnormal_count} flagged abnormal."
            )
            telemetry.node_latencies_ms["lab_agent"] = (
                telemetry.node_latencies_ms.get("lab_agent", 0.0) + elapsed[0]
            )
            return {"lab_flags": flags, "trace_log": [trace_msg]}
        except Exception as exc:  # noqa: BLE001
            telemetry.record_tool_call("evaluate_lab_panels", False, elapsed[0], str(exc))
            return {
                "errors": [f"LabAgent error: {exc}"],
                "trace_log": [f"[LabAgent] Failed: {exc}"],
            }
