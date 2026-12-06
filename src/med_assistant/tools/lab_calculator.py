"""Deterministic Python/Pandas laboratory reference-range evaluator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from med_assistant.domain.schemas import (
    FlagStatus,
    LabFlagResult,
    LabValueInput,
    ToolExecutionError,
)


def load_reference_ranges(path: Path | str = Path("config/reference_ranges.json")) -> dict[str, Any]:
    """Load laboratory reference ranges from JSON configuration."""
    p = Path(path)
    if not p.exists():
        raise ToolExecutionError(f"Reference ranges file not found: {p}")
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ToolExecutionError(f"Failed to parse reference ranges: {exc}") from exc


def _resolve_range_entry(
    name: str, reference_ranges: dict[str, Any]
) -> tuple[str, dict[str, Any] | None]:
    key_norm = name.strip().lower()
    for code, entry in reference_ranges.items():
        if code.lower() == key_norm:
            return entry.get("canonical_name", code), entry
        aliases = [a.lower() for a in entry.get("aliases", [])]
        if key_norm in aliases:
            return entry.get("canonical_name", code), entry
    return name.strip(), None


def evaluate_lab_panels(
    lab_values: list[LabValueInput],
    reference_ranges_path: Path | str = Path("config/reference_ranges.json"),
    reference_ranges: dict[str, Any] | None = None,
) -> list[LabFlagResult]:
    """Evaluate laboratory values against supplied or configured reference ranges using Pandas."""
    if not lab_values:
        return []

    ranges = reference_ranges if reference_ranges is not None else load_reference_ranges(reference_ranges_path)

    rows = []
    for lv in lab_values:
        canonical_name, entry = _resolve_range_entry(lv.name, ranges)
        ref_low = lv.reference_low if lv.reference_low is not None else (entry.get("low") if entry else None)
        ref_high = lv.reference_high if lv.reference_high is not None else (entry.get("high") if entry else None)
        crit_low = entry.get("critical_low") if entry else None
        crit_high = entry.get("critical_high") if entry else None
        unit = lv.unit or (entry.get("unit", "") if entry else "")
        rows.append(
            {
                "name": lv.name,
                "canonical_name": canonical_name,
                "value": float(lv.value),
                "unit": unit,
                "ref_low": ref_low,
                "ref_high": ref_high,
                "crit_low": crit_low,
                "crit_high": crit_high,
            }
        )

    df = pd.DataFrame(rows)
    results: list[LabFlagResult] = []

    for record in df.to_dict(orient="records"):
        val = float(record["value"])
        ref_low = record["ref_low"] if pd.notna(record["ref_low"]) else None
        ref_high = record["ref_high"] if pd.notna(record["ref_high"]) else None
        crit_low = record["crit_low"] if pd.notna(record["crit_low"]) else None
        crit_high = record["crit_high"] if pd.notna(record["crit_high"]) else None

        if ref_low is None and ref_high is None:
            status = FlagStatus.UNKNOWN_RANGE
            explanation = f"{record['canonical_name']}={val} {record['unit']}: no reference range available."
        elif (crit_low is not None and val <= float(crit_low)) or (
            crit_high is not None and val >= float(crit_high)
        ):
            status = FlagStatus.CRITICAL
            explanation = (
                f"{record['canonical_name']}={val} {record['unit']} is in CRITICAL range "
                f"(ref {ref_low}–{ref_high})."
            )
        elif ref_low is not None and val < float(ref_low):
            status = FlagStatus.LOW
            explanation = (
                f"{record['canonical_name']}={val} {record['unit']} is BELOW reference range "
                f"({ref_low}–{ref_high})."
            )
        elif ref_high is not None and val > float(ref_high):
            status = FlagStatus.HIGH
            explanation = (
                f"{record['canonical_name']}={val} {record['unit']} is ABOVE reference range "
                f"({ref_low}–{ref_high})."
            )
        else:
            status = FlagStatus.NORMAL
            explanation = (
                f"{record['canonical_name']}={val} {record['unit']} is within reference range "
                f"({ref_low}–{ref_high})."
            )

        results.append(
            LabFlagResult(
                name=str(record["name"]),
                canonical_name=str(record["canonical_name"]),
                value=val,
                unit=str(record["unit"]),
                reference_low=float(ref_low) if ref_low is not None else None,
                reference_high=float(ref_high) if ref_high is not None else None,
                status=status,
                explanation=explanation,
            )
        )

    return results
