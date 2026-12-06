"""Clinical Analysis Agent: extracts structured symptoms and history from text/PDF."""

from __future__ import annotations

import json
import re

from med_assistant.domain.schemas import ClinicalSummary, Modality
from med_assistant.graph.state import MedAssistantState
from med_assistant.providers.factory import ProviderFactory
from med_assistant.telemetry import measure_latency
from med_assistant.tools.document_parser import extract_clinical_document

_KNOWN_SYMPTOM_KEYWORDS = [
    "fever",
    "cough",
    "productive cough",
    "dyspnea",
    "shortness of breath",
    "chest pain",
    "pleuritic chest pain",
    "fatigue",
    "chills",
    "night sweats",
    "weight loss",
    "palpable lump",
    "breast mass",
    "skin dimpling",
    "headache",
    "nausea",
    "tachypnea",
    "hypoxia",
]


_NEGATION_PREFIX_RE = re.compile(
    r"\b(?:no|not|without|denies|denied|absent|free of)\s+([^.;,\n]+)",
    re.IGNORECASE,
)


def _heuristic_extract_clinical(text: str) -> ClinicalSummary:
    lower = text.lower()
    negated_spans = [m.group(1) for m in _NEGATION_PREFIX_RE.finditer(lower)]

    found: list[str] = []
    for sym in _KNOWN_SYMPTOM_KEYWORDS:
        if sym in lower and not any(sym in neg for neg in negated_spans):
            found.append(sym)
    # Remove shorter substring duplicates like 'cough' if 'productive cough' is present
    if "productive cough" in found and "cough" in found:
        found.remove("cough")
    if "pleuritic chest pain" in found and "chest pain" in found:
        found.remove("chest pain")

    dur_match = re.search(r"(\d+\s+(?:day|days|week|weeks|month|months))", lower)
    duration = dur_match.group(1) if dur_match else None

    if any(k in lower for k in ("severe", "acute", "worsening", "marked")):
        severity = "moderate-to-severe"
    elif any(k in lower for k in ("mild", "slight")):
        severity = "mild"
    else:
        severity = "unspecified" if found else None

    history_notes: list[str] = []
    if "smok" in lower:
        history_notes.append("Smoking history mentioned in synthetic note.")
    if "diabet" in lower:
        history_notes.append("Diabetes mentioned in synthetic note.")
    if "hypertens" in lower:
        history_notes.append("Hypertension mentioned in synthetic note.")
    if "family history" in lower:
        history_notes.append("Family history noted in synthetic record.")

    return ClinicalSummary(
        symptoms=found,
        duration=duration,
        severity=severity,
        history_notes=history_notes,
        extracted_text_snippet=text[:400],
    )


def clinical_agent_node(
    state: MedAssistantState,
    provider_factory: ProviderFactory,
) -> dict:
    """Extract structured symptoms and history from symptom text and/or PDF report."""
    case = state["case_input"]
    telemetry = state["telemetry"]
    modalities = state.get("active_modalities", [])

    if Modality.SYMPTOMS not in modalities and Modality.PDF not in modalities:
        return {"trace_log": ["[ClinicalAgent] Skipped (no symptom text or PDF)."]}

    with measure_latency() as elapsed:
        try:
            doc = extract_clinical_document(pdf_path=case.pdf_path, raw_text=case.symptom_text)
            telemetry.record_tool_call("extract_clinical_document", True, elapsed[0])
        except Exception as exc:  # noqa: BLE001
            telemetry.record_tool_call("extract_clinical_document", False, elapsed[0], str(exc))
            return {
                "errors": [f"ClinicalAgent document error: {exc}"],
                "trace_log": [f"[ClinicalAgent] Document extraction failed: {exc}"],
            }

        summary = _heuristic_extract_clinical(doc.raw_text)

        if doc.raw_text.strip():
            system_prompt = (
                "Extract structured symptoms, duration, severity, and history_notes as JSON "
                "with keys: symptoms (list[str]), duration (str|null), severity (str|null), "
                "history_notes (list[str]). Do not diagnose."
            )
            try:
                resp_text, usage, provider_name = provider_factory.generate_text_with_fallback(
                    system_prompt, doc.raw_text
                )
                telemetry.add_tokens(usage)
                telemetry.record_provider(provider_name)
                json_match = re.search(r"\{.*\}", resp_text, re.DOTALL)
                if json_match:
                    parsed = json.loads(json_match.group(0))
                    if isinstance(parsed.get("symptoms"), list) and parsed["symptoms"]:
                        summary = ClinicalSummary(
                            symptoms=[str(s) for s in parsed["symptoms"]],
                            duration=parsed.get("duration") or summary.duration,
                            severity=parsed.get("severity") or summary.severity,
                            history_notes=[str(h) for h in parsed.get("history_notes", summary.history_notes)],
                            extracted_text_snippet=doc.raw_text[:400],
                        )
            except Exception:  # noqa: BLE001
                # Heuristic summary already populated
                pass

    telemetry.node_latencies_ms["clinical_agent"] = (
        telemetry.node_latencies_ms.get("clinical_agent", 0.0) + elapsed[0]
    )
    return {
        "clinical_summary": summary,
        "extracted_pdf_labs": doc.extracted_labs,
        "trace_log": [
            f"[ClinicalAgent] Extracted {len(summary.symptoms)} symptom(s): {summary.symptoms}"
        ],
    }
