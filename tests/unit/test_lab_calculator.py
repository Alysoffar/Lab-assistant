"""Unit tests for the deterministic Pandas laboratory reference-range evaluator."""

from __future__ import annotations

from med_assistant.domain.schemas import FlagStatus, LabValueInput
from med_assistant.tools.lab_calculator import evaluate_lab_panels


def test_evaluate_lab_panels_flags_all_statuses() -> None:
    labs = [
        LabValueInput(name="WBC", value=7.2, unit="K/uL"),
        LabValueInput(name="Hemoglobin", value=9.5, unit="g/dL"),
        LabValueInput(name="CRP", value=45.0, unit="mg/L"),
        LabValueInput(name="CRP", value=150.0, unit="mg/L"),
        LabValueInput(name="CUSTOM_MARKER", value=12.0, unit="U/L"),
    ]
    results = evaluate_lab_panels(labs)
    assert len(results) == 5
    assert results[0].status == FlagStatus.NORMAL
    assert results[1].status == FlagStatus.LOW
    assert results[2].status == FlagStatus.HIGH
    assert results[3].status == FlagStatus.CRITICAL
    assert results[4].status == FlagStatus.UNKNOWN_RANGE


def test_evaluate_lab_panels_respects_custom_supplied_ranges() -> None:
    labs = [
        LabValueInput(
            name="CUSTOM_TEST",
            value=25.0,
            unit="mg/dL",
            reference_low=10.0,
            reference_high=20.0,
        )
    ]
    results = evaluate_lab_panels(labs)
    assert results[0].status == FlagStatus.HIGH
