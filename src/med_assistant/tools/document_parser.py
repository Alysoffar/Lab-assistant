"""PDF and clinical symptom document extraction tool."""

from __future__ import annotations

import re
from pathlib import Path

from pydantic import BaseModel, Field
from pypdf import PdfReader

from med_assistant.domain.schemas import LabValueInput, ToolExecutionError

_LAB_LINE_PATTERN = re.compile(
    r"(?P<name>WBC|HGB|Hemoglobin|PLT|Platelets|CRP|Glucose|GLU|Creatinine|CREAT|Sodium|NA|Potassium|K|ALT|AST|Troponin|D-Dimer)"
    r"\s*[:=]\s*(?P<value>-?\d+(?:\.\d+)?)\s*(?P<unit>[A-Za-z/%]+)?",
    re.IGNORECASE,
)


class ExtractedDocument(BaseModel):
    """Structured output of extract_clinical_document."""

    raw_text: str = ""
    extracted_labs: list[LabValueInput] = Field(default_factory=list)
    page_count: int = 0
    source_type: str = "text"


def extract_clinical_document(
    pdf_path: str | Path | None = None,
    raw_text: str | None = None,
) -> ExtractedDocument:
    """Extract text and any structured lab measurements from a PDF or raw clinical note."""
    combined_parts: list[str] = []
    page_count = 0
    source_type = "text"

    if pdf_path is not None:
        path = Path(pdf_path)
        if not path.exists():
            raise ToolExecutionError(f"PDF document not found: {path}")
        try:
            reader = PdfReader(str(path))
            page_count = len(reader.pages)
            source_type = "pdf"
            for page in reader.pages:
                txt = page.extract_text() or ""
                if txt.strip():
                    combined_parts.append(txt.strip())
        except Exception as exc:  # noqa: BLE001
            raise ToolExecutionError(f"Failed to parse PDF '{path}': {exc}") from exc

    if raw_text and raw_text.strip():
        combined_parts.append(raw_text.strip())

    full_text = "\n\n".join(combined_parts).strip()
    extracted_labs: list[LabValueInput] = []
    seen_names: set[str] = set()

    for match in _LAB_LINE_PATTERN.finditer(full_text):
        name = match.group("name").strip()
        val_str = match.group("value")
        unit = (match.group("unit") or "").strip()
        if name.lower() not in seen_names:
            seen_names.add(name.lower())
            extracted_labs.append(LabValueInput(name=name, value=float(val_str), unit=unit))

    return ExtractedDocument(
        raw_text=full_text,
        extracted_labs=extracted_labs,
        page_count=page_count,
        source_type=source_type,
    )
