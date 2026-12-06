"""Callable deterministic and external tools for the medical assistant."""

from med_assistant.tools.document_parser import extract_clinical_document
from med_assistant.tools.lab_calculator import evaluate_lab_panels, load_reference_ranges
from med_assistant.tools.pubmed_client import search_pubmed_evidence
from med_assistant.tools.vision_analyzer import analyze_medical_image

__all__ = [
    "analyze_medical_image",
    "evaluate_lab_panels",
    "extract_clinical_document",
    "load_reference_ranges",
    "search_pubmed_evidence",
]
