"""Deterministic safety, conflict-detection, and abstention policies."""

from __future__ import annotations

from med_assistant.domain.schemas import (
    ClinicalSummary,
    FlagStatus,
    ImageFinding,
    LabFlagResult,
    Modality,
    PubMedCitation,
)

EDUCATIONAL_DISCLAIMER = (
    "EDUCATIONAL DISCLAIMER: This output is a preliminary educational assessment "
    "generated from synthetic or non-paired public data. It is NOT a clinical diagnosis, "
    "medical advice, or a substitute for evaluation by a qualified healthcare professional."
)

SYNTHETIC_CASE_NOTICE = (
    "SYNTHETIC / PUBLIC DATASET NOTICE: Public imaging datasets (e.g., MedMNIST, BreakHis) "
    "are not paired with real patient clinical histories. Scenarios are explicitly synthetic."
)

_RESPIRATORY_RED_FLAG_SYMPTOMS = {
    "dyspnea",
    "shortness of breath",
    "fever",
    "productive cough",
    "hemoptysis",
    "pleuritic chest pain",
    "hypoxia",
    "tachypnea",
}

_NORMAL_IMAGE_LABELS = {"normal", "benign", "no_finding", "negative"}
_ABNORMAL_IMAGE_LABELS = {
    "pneumonia",
    "opacity",
    "effusion",
    "consolidation",
    "malignant",
    "carcinoma",
    "infiltrate",
}


def detect_modality_conflicts(
    image_finding: ImageFinding | None,
    clinical_summary: ClinicalSummary | None,
    lab_flags: list[LabFlagResult],
) -> list[str]:
    """Detect deterministic cross-modal conflicts between imaging, symptoms, and labs."""
    conflicts: list[str] = []

    symptoms_lower = {s.lower().strip() for s in (clinical_summary.symptoms if clinical_summary else [])}
    abnormal_labs = [
        lf for lf in lab_flags if lf.status in {FlagStatus.HIGH, FlagStatus.LOW, FlagStatus.CRITICAL}
    ]
    inflammatory_labs = [
        lf
        for lf in abnormal_labs
        if any(k in lf.canonical_name.lower() for k in ("white blood", "c-reactive", "d-dimer"))
        and lf.status in {FlagStatus.HIGH, FlagStatus.CRITICAL}
    ]

    if image_finding is not None:
        pred_lower = image_finding.predicted_label.lower().strip()
        is_normal_img = any(tok in pred_lower for tok in _NORMAL_IMAGE_LABELS)
        is_abnormal_img = any(tok in pred_lower for tok in _ABNORMAL_IMAGE_LABELS)

        has_red_flag_resp = any(
            any(rf in sym for rf in _RESPIRATORY_RED_FLAG_SYMPTOMS) for sym in symptoms_lower
        )

        # Conflict 1: Normal image finding despite severe respiratory symptoms or elevated inflammatory markers
        if is_normal_img and (has_red_flag_resp or len(inflammatory_labs) > 0):
            conflicts.append(
                f"Image reported '{image_finding.predicted_label}' (conf={image_finding.confidence:.2f}), "
                "which conflicts with active respiratory/inflammatory symptoms or elevated inflammatory labs."
            )

        # Conflict 2: Abnormal image finding despite completely asymptomatic presentation and normal labs
        if (
            is_abnormal_img
            and clinical_summary is not None
            and len(symptoms_lower) == 0
            and len(abnormal_labs) == 0
        ):
            conflicts.append(
                f"Image suggests '{image_finding.predicted_label}', but no corroborating symptoms "
                "or abnormal laboratory markers were provided."
            )

        # Conflict 3: Low confidence image prediction
        if image_finding.confidence < 0.55:
            conflicts.append(
                f"Image classification confidence is low ({image_finding.confidence:.2f} < 0.55) "
                f"for label '{image_finding.predicted_label}'."
            )

    return conflicts


def evaluate_abstention_policy(
    active_modalities: list[Modality],
    image_finding: ImageFinding | None,
    clinical_summary: ClinicalSummary | None,
    lab_flags: list[LabFlagResult],
    citations: list[PubMedCitation],
    conflicts: list[str],
    loop_count: int,
    max_loops: int,
) -> tuple[bool, list[str]]:
    """Determine whether the system must abstain due to insufficient or conflicting evidence."""
    reasons: list[str] = []

    if not active_modalities:
        reasons.append("No usable clinical modalities (image, symptoms, labs, or PDF) were provided.")
        return True, reasons

    has_symptoms = clinical_summary is not None and len(clinical_summary.symptoms) > 0
    has_image = image_finding is not None
    has_known_labs = any(lf.status != FlagStatus.UNKNOWN_RANGE for lf in lab_flags)

    # Insufficient data: only unknown-range labs and nothing else
    if not has_symptoms and not has_image and not has_known_labs:
        reasons.append(
            "Available data is insufficient: no symptoms, no image findings, and all lab values lack reference ranges."
        )

    # Single weak modality without corroboration
    if len(active_modalities) == 1 and Modality.LABS in active_modalities and not has_known_labs:
        reasons.append("Only unmapped laboratory parameters were supplied without clinical context.")

    if has_image and image_finding is not None and image_finding.confidence < 0.45 and not has_symptoms:
        reasons.append(
            f"Image confidence ({image_finding.confidence:.2f}) is below safe educational threshold (0.45) "
            "and lacks symptom context."
        )

    # Unresolved conflicts after exhausting verification retries
    if conflicts and loop_count >= max_loops:
        reasons.append(
            f"Cross-modal conflicts remained unresolved after {loop_count} verification loop(s): "
            + "; ".join(conflicts)
        )

    # No evidence retrieved when abnormal findings exist
    has_abnormal_labs = any(
        lf.status in {FlagStatus.HIGH, FlagStatus.LOW, FlagStatus.CRITICAL} for lf in lab_flags
    )
    if (has_abnormal_labs or (has_image and image_finding and image_finding.predicted_label.lower() not in _NORMAL_IMAGE_LABELS)) and not citations and not has_symptoms:
        reasons.append("Abnormal findings lack both clinical symptom context and supporting literature citations.")

    return len(reasons) > 0, reasons
