"""Typed LangGraph shared state definition with reducers."""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from med_assistant.domain.schemas import (
    CaseInput,
    ClinicalSummary,
    EducationalReport,
    ImageFinding,
    LabFlagResult,
    LabValueInput,
    Modality,
    PubMedCitation,
    VerificationResult,
)
from med_assistant.telemetry import RunTelemetry


class MedAssistantState(TypedDict, total=False):
    """Shared state passed across LangGraph agent nodes."""

    case_input: CaseInput
    active_modalities: list[Modality]
    extracted_pdf_labs: list[LabValueInput]
    image_finding: ImageFinding | None
    clinical_summary: ClinicalSummary | None
    lab_flags: list[LabFlagResult]
    citations: list[PubMedCitation]
    verification: VerificationResult | None
    report: EducationalReport | None
    loop_count: int
    max_loops: int
    trace_log: Annotated[list[str], operator.add]
    errors: Annotated[list[str], operator.add]
    telemetry: RunTelemetry
