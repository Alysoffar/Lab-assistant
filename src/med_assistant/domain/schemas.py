"""Core domain schemas, enums, and typed exceptions."""

from __future__ import annotations

from enum import Enum
from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Custom Domain Exceptions
# ---------------------------------------------------------------------------


class MedAssistantError(Exception):
    """Base exception for the Intelligent Medical Assistant domain."""


class ValidationError(MedAssistantError):
    """Raised when input or schema validation fails."""


class ToolExecutionError(MedAssistantError):
    """Raised when a deterministic or external tool fails."""


class ProviderUnavailableError(MedAssistantError):
    """Raised when all configured LLM/VLM providers fail or are unreachable."""


class AbstentionRequiredError(MedAssistantError):
    """Raised when safety/evidence rules require abstention."""


# ---------------------------------------------------------------------------
# Domain Enums
# ---------------------------------------------------------------------------


class Modality(str, Enum):
    IMAGE = "image"
    SYMPTOMS = "symptoms"
    LABS = "labs"
    PDF = "pdf"


class ImageModalityType(str, Enum):
    CHEST_XRAY = "chest_xray"
    HISTOLOGY = "histology"
    UNKNOWN = "unknown"


class FlagStatus(str, Enum):
    LOW = "LOW"
    NORMAL = "NORMAL"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"
    UNKNOWN_RANGE = "UNKNOWN_RANGE"


class VerificationDecision(str, Enum):
    PASS = "pass"
    RETRY_IMAGE_AND_RESEARCH = "retry_image_and_research"
    ABSTAIN = "abstain"


# ---------------------------------------------------------------------------
# Input & Tool Schemas
# ---------------------------------------------------------------------------


class LabValueInput(BaseModel):
    """A single laboratory measurement provided by the user or parsed from PDF."""

    name: str = Field(..., min_length=1)
    value: float
    unit: str = Field(default="")
    reference_low: float | None = Field(default=None)
    reference_high: float | None = Field(default=None)


class LabFlagResult(BaseModel):
    """Evaluated lab measurement with reference-range flag."""

    name: str
    canonical_name: str
    value: float
    unit: str
    reference_low: float | None = None
    reference_high: float | None = None
    status: FlagStatus
    explanation: str


class ImageFinding(BaseModel):
    """Structured output from medical image analysis."""

    predicted_label: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    modality_type: ImageModalityType = ImageModalityType.UNKNOWN
    observations: list[str] = Field(default_factory=list)
    gradcam_path: str | None = None
    gradcam_note: str = ""
    provider_used: str = ""
    pass_number: int = Field(default=1, ge=1)


class ClinicalSummary(BaseModel):
    """Structured symptoms and synthetic clinical history."""

    symptoms: list[str] = Field(default_factory=list)
    duration: str | None = None
    severity: str | None = None
    history_notes: list[str] = Field(default_factory=list)
    extracted_text_snippet: str = ""


class PubMedCitation(BaseModel):
    """A peer-reviewed article citation retrieved from PubMed E-utilities."""

    pmid: str
    title: str
    journal: str = ""
    year: str = ""
    url: str
    abstract_snippet: str = ""
    query_used: str = ""

    @field_validator("pmid")
    @classmethod
    def validate_pmid(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned.isdigit():
            raise ValueError(f"PMID must be numeric, got: {v!r}")
        return cleaned


class VerificationResult(BaseModel):
    """Outcome of cross-modal verification and uncertainty evaluation."""

    decision: VerificationDecision
    conflicts: list[str] = Field(default_factory=list)
    uncertainty_reasons: list[str] = Field(default_factory=list)
    refined_image_prompt: str | None = None
    refined_pubmed_query: str | None = None
    confidence_score: float = Field(default=0.0, ge=0.0, le=1.0)


class EducationalReport(BaseModel):
    """Final educational assessment or structured abstention report."""

    case_id: str
    is_synthetic: bool = True
    synthetic_label: str = "SYNTHETIC_EDUCATIONAL_CASE"
    abstained: bool = False
    abstention_reasons: list[str] = Field(default_factory=list)
    summary: str
    image_section: str = ""
    clinical_section: str = ""
    lab_section: str = ""
    evidence_section: str = ""
    uncertainty_section: str = ""
    citations: list[PubMedCitation] = Field(default_factory=list)
    lab_flags: list[LabFlagResult] = Field(default_factory=list)
    disclaimer: str


class CaseInput(BaseModel):
    """Top-level input representing a synthetic or public educational case."""

    case_id: str = Field(..., min_length=1)
    title: str = Field(default="Untitled Synthetic Case")
    is_synthetic: bool = Field(default=True)
    synthetic_label: str = Field(default="SYNTHETIC_EDUCATIONAL_CASE (Non-paired public/synthetic data)")
    image_path: str | None = None
    image_modality: ImageModalityType = ImageModalityType.UNKNOWN
    symptom_text: str | None = None
    lab_values: list[LabValueInput] = Field(default_factory=list)
    pdf_path: str | None = None
    ground_truth_image_label: str | None = None
    expected_lab_flags: dict[str, FlagStatus] = Field(default_factory=dict)
    expected_abstain: bool = False
