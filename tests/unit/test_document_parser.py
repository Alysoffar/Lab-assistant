"""Unit tests for PDF/text document extraction and negation-aware symptom extraction."""

from __future__ import annotations

from pathlib import Path

from med_assistant.agents.clinical_agent import _heuristic_extract_clinical
from med_assistant.tools.document_parser import extract_clinical_document


def test_extract_clinical_document_from_pdf_and_labs() -> None:
    pdf_path = Path("Project_1_Medical_Assistant.pdf")
    doc = extract_clinical_document(
        pdf_path=pdf_path,
        raw_text="Synthetic Lab Note: WBC: 14.8 K/uL, CRP = 52.0 mg/L",
    )
    assert doc.page_count >= 1
    assert "Intelligent Medical Assistant" in doc.raw_text
    assert len(doc.extracted_labs) == 2
    assert doc.extracted_labs[0].name.upper() == "WBC"
    assert doc.extracted_labs[0].value == 14.8


def test_negation_aware_symptom_extraction() -> None:
    summary = _heuristic_extract_clinical("Mild fatigue for 2 days without cough or fever.")
    assert "fatigue" in summary.symptoms
    assert "cough" not in summary.symptoms
    assert "fever" not in summary.symptoms
