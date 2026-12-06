"""Research Agent: retrieves peer-reviewed PubMed evidence via E-utilities."""

from __future__ import annotations

from med_assistant.config import Settings
from med_assistant.domain.schemas import FlagStatus
from med_assistant.graph.state import MedAssistantState
from med_assistant.providers.cache import ResponseCache
from med_assistant.telemetry import measure_latency
from med_assistant.tools.pubmed_client import search_pubmed_evidence


def _build_pubmed_query(state: MedAssistantState) -> str:
    verification = state.get("verification")
    if verification and verification.refined_pubmed_query:
        return verification.refined_pubmed_query

    terms: list[str] = []
    image_finding = state.get("image_finding")
    if image_finding:
        lbl = image_finding.predicted_label.lower()
        if "pneumonia" in lbl or "opacity" in lbl:
            terms.append("community acquired pneumonia chest radiography")
        elif "malignant" in lbl:
            terms.append("breast histopathology malignancy biopsy")
        elif lbl not in {"normal", "benign", "indeterminate"}:
            terms.append(lbl.replace("_", " "))

    clinical = state.get("clinical_summary")
    if clinical and clinical.symptoms:
        terms.extend(clinical.symptoms[:2])

    abnormal_labs = [
        lf.canonical_name
        for lf in state.get("lab_flags", [])
        if lf.status in {FlagStatus.HIGH, FlagStatus.LOW, FlagStatus.CRITICAL}
    ]
    if abnormal_labs:
        terms.extend(abnormal_labs[:2])

    if not terms:
        return ""

    # Add medical evaluation context so mild/single-symptom queries stay clinically grounded
    if len(terms) == 1:
        terms.append("differential diagnosis primary care evaluation")
    else:
        terms.append("clinical diagnosis review")

    return " ".join(dict.fromkeys(terms))


def research_agent_node(
    state: MedAssistantState,
    settings: Settings,
    cache: ResponseCache | None = None,
) -> dict:
    """Query PubMed E-utilities for supporting educational literature."""
    telemetry = state["telemetry"]
    query = _build_pubmed_query(state)

    if not query:
        return {
            "citations": [],
            "trace_log": ["[ResearchAgent] Skipped (insufficient terms for PubMed query)."],
        }

    ncbi_key = settings.ncbi_api_key.get_secret_value() if settings.ncbi_api_key else None

    with measure_latency() as elapsed:
        try:
            citations = search_pubmed_evidence(
                query=query,
                max_results=3,
                ncbi_api_key=ncbi_key,
                rate_limit_per_sec=settings.pubmed_rate_limit_per_sec,
                timeout_s=settings.request_timeout_s,
                cache=cache,
            )
            telemetry.record_tool_call("search_pubmed_evidence", True, elapsed[0])
            telemetry.node_latencies_ms["research_agent"] = (
                telemetry.node_latencies_ms.get("research_agent", 0.0) + elapsed[0]
            )
            return {
                "citations": citations,
                "trace_log": [
                    f"[ResearchAgent] Query='{query}' -> {len(citations)} PubMed citation(s)."
                ],
            }
        except Exception as exc:  # noqa: BLE001
            telemetry.record_tool_call("search_pubmed_evidence", False, elapsed[0], str(exc))
            return {
                "citations": state.get("citations", []),
                "errors": [f"ResearchAgent error: {exc}"],
                "trace_log": [f"[ResearchAgent] Failed for query='{query}': {exc}"],
            }
