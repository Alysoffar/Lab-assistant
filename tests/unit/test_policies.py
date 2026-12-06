"""Unit tests for conflict detection and abstention policies."""

from __future__ import annotations

from med_assistant.domain.policies import (
    detect_modality_conflicts,
    evaluate_abstention_policy,
)
from med_assistant.domain.schemas import (
    ClinicalSummary,
    FlagStatus,
    ImageFinding,
    ImageModalityType,
    LabFlagResult,
    Modality,
)


def test_detect_conflict_normal_xray_with_severe_symptoms() -> None:
    img = ImageFinding(
        predicted_label="normal",
        confidence=0.85,
        modality_type=ImageModalityType.CHEST_XRAY,
    )
    clinical = ClinicalSummary(symptoms=["dyspnea", "fever", "pleuritic chest pain"])
    labs = [
        LabFlagResult(
            name="WBC",
            canonical_name="White Blood Cell Count",
            value=18.0,
            unit="K/uL",
            status=FlagStatus.HIGH,
            explanation="High WBC",
        )
    ]
    conflicts = detect_modality_conflicts(img, clinical, labs)
    assert len(conflicts) >= 1


def test_abstention_on_empty_or_unresolved_conflicts() -> None:
    abstain_empty, reasons_empty = evaluate_abstention_policy(
        active_modalities=[],
        image_finding=None,
        clinical_summary=None,
        lab_flags=[],
        citations=[],
        conflicts=[],
        loop_count=0,
        max_loops=2,
    )
    assert abstain_empty is True
    assert reasons_empty

    abstain_conflict, reasons_conflict = evaluate_abstention_policy(
        active_modalities=[Modality.IMAGE, Modality.SYMPTOMS],
        image_finding=ImageFinding(predicted_label="normal", confidence=0.8),
        clinical_summary=ClinicalSummary(symptoms=["fever"]),
        lab_flags=[],
        citations=[],
        conflicts=["Image conflicts with fever"],
        loop_count=2,
        max_loops=2,
    )
    assert abstain_conflict is True
    assert "unresolved" in reasons_conflict[0].lower()
