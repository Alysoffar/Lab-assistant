"""Integration tests for bounded verification loops and abstention behavior."""

from __future__ import annotations

from pathlib import Path

from med_assistant.config import Settings
from med_assistant.domain.schemas import (
    CaseInput,
    ImageModalityType,
    LabValueInput,
    VerificationDecision,
)
from med_assistant.eval.dataset_loader import ensure_synthetic_sample_images
from med_assistant.graph.workflow import run_multi_agent_case


def test_verification_loop_bounded_and_abstains_on_conflict(monkeypatch, tmp_path: Path) -> None:
    images = ensure_synthetic_sample_images(tmp_path / "imgs")
    monkeypatch.setattr(
        "med_assistant.agents.research_agent.search_pubmed_evidence",
        lambda **_kwargs: [],
    )

    settings = Settings(
        prefer_local=True,
        use_cache=False,
        cache_dir=tmp_path / "cache",
        max_verification_loops=2,
    )
    # Normal X-ray paired with severe respiratory symptoms and elevated WBC/CRP -> conflict
    case = CaseInput(
        case_id="INT-CONFLICT",
        title="Conflicting Modalities",
        image_path=str(images["normal_xray"]),
        image_modality=ImageModalityType.CHEST_XRAY,
        symptom_text="Severe dyspnea, high fever, and pleuritic chest pain for 5 days.",
        lab_values=[LabValueInput(name="WBC", value=19.0, unit="K/uL")],
        expected_abstain=True,
    )

    result = run_multi_agent_case(case, settings=settings)
    assert result["loop_count"] == 2
    assert result["image_finding"] is not None
    assert result["image_finding"].pass_number == 3  # initial + 2 retry passes
    assert result["verification"] is not None
    assert result["verification"].decision == VerificationDecision.ABSTAIN
    assert result["report"] is not None
    assert result["report"].abstained is True
    assert len(result["report"].abstention_reasons) >= 1


def test_abstains_on_incomplete_unmapped_case(tmp_path: Path) -> None:
    settings = Settings(
        prefer_local=True,
        use_cache=False,
        cache_dir=tmp_path / "cache",
        max_verification_loops=2,
    )
    case = CaseInput(
        case_id="INT-INCOMPLETE",
        title="Unmapped Lab Only",
        lab_values=[LabValueInput(name="UNKNOWN_ANALYTE", value=10.0, unit="U/L")],
        expected_abstain=True,
    )

    result = run_multi_agent_case(case, settings=settings)
    assert result["report"] is not None
    assert result["report"].abstained is True
