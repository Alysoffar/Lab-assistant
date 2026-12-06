"""Integration tests for LangGraph routing and end-to-end multimodal execution."""

from __future__ import annotations

from pathlib import Path

from med_assistant.config import Settings
from med_assistant.domain.schemas import (
    CaseInput,
    FlagStatus,
    ImageModalityType,
    LabValueInput,
    PubMedCitation,
)
from med_assistant.eval.dataset_loader import ensure_synthetic_sample_images
from med_assistant.graph.workflow import run_multi_agent_case


def test_multi_agent_graph_happy_path_offline(monkeypatch, tmp_path: Path) -> None:
    images = ensure_synthetic_sample_images(tmp_path / "imgs")

    monkeypatch.setattr(
        "med_assistant.agents.research_agent.search_pubmed_evidence",
        lambda **_kwargs: [
            PubMedCitation(
                pmid="39000001",
                title="Educational review of chest radiography in pneumonia.",
                journal="Radiology Education",
                year="2024",
                url="https://pubmed.ncbi.nlm.nih.gov/39000001/",
            )
        ],
    )

    settings = Settings(
        prefer_local=True,
        use_cache=False,
        cache_dir=tmp_path / "cache",
        max_verification_loops=2,
    )
    case = CaseInput(
        case_id="INT-001",
        title="Happy Path Pneumonia",
        image_path=str(images["pneumonia_xray"]),
        image_modality=ImageModalityType.CHEST_XRAY,
        symptom_text="Acute productive cough and fever for 4 days.",
        lab_values=[
            LabValueInput(name="WBC", value=15.0, unit="K/uL"),
            LabValueInput(name="CRP", value=60.0, unit="mg/L"),
        ],
    )

    result = run_multi_agent_case(case, settings=settings)
    report = result["report"]
    assert report is not None
    assert report.abstained is False
    assert report.is_synthetic is True
    assert "NOT a clinical diagnosis" in report.disclaimer
    assert result["image_finding"] is not None
    assert result["image_finding"].gradcam_path is not None
    assert Path(result["image_finding"].gradcam_path).exists()
    assert len(report.lab_flags) == 2
    assert report.lab_flags[0].status == FlagStatus.HIGH
    assert len(report.citations) == 1
