"""Pydantic contracts for every Phase-1 artifact.

The dossier is assembled from these objects; downstream code must never invent
fields outside this schema.
"""
from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

Confidence = Literal["low", "medium", "high"]
MAX_SUMMARY_WORDS = 150


class Verdict(str, Enum):
    supported = "Supported"
    partial = "Partially supported"
    not_supported = "Not supported"
    cannot = "Cannot be assessed"


class RubricLabel(str, Enum):
    verified = "Verified"
    contradicted = "Contradicted"
    cannot = "Cannot be assessed"


class CheckStatus(str, Enum):
    passed = "passed"
    failed = "failed"
    cannot_run = "cannot_run"
    not_applicable = "not_applicable"


class EvaluationStatus(str, Enum):
    """Was the claim judged at all? Distinct from the four verdicts."""

    not_evaluated = "Not evaluated"
    evaluated = "Evaluated"


class GapKind(str, Enum):
    documented = "documented_problem"
    missing = "missing_information"


class Recommendation(str, Enum):
    accept = "Accept"
    minor = "Minor revision"
    major = "Major revision"
    reject = "Reject"


class Chunk(BaseModel):
    """Smallest citable unit: paragraph, table, figure caption, code block or data sheet."""

    id: str
    paper_id: str
    kind: Literal["text", "table", "figure", "supplement", "code", "sheet", "readme"]
    text: str
    page: int | None = None
    section: str | None = None
    label: str | None = None
    file: str | None = None
    line_start: int | None = None
    line_end: int | None = None
    bbox: list[float] | None = None
    meta: dict = Field(default_factory=dict)


class Citation(BaseModel):
    chunk_id: str
    quote: str
    location: str | None = None


class Check(BaseModel):
    name: str
    status: CheckStatus
    detail: str
    citations: list[Citation] = Field(default_factory=list)
    value: float | str | None = None
    expected: float | str | None = None
    tolerance: float | None = None


CheckResult = Check  # backwards-compatible name used by the renderer


class ClaimVerdict(BaseModel):
    verdict: Verdict = Verdict.cannot
    rubric_label: RubricLabel = RubricLabel.cannot
    evaluation: EvaluationStatus = EvaluationStatus.not_evaluated
    citations: list[Citation] = Field(default_factory=list)
    notes: str = ""

    @model_validator(mode="after")
    def _sync(self):
        self.rubric_label = coerce_rubric_label(self.rubric_label, self.verdict)
        if self.verdict is not Verdict.cannot:
            self.evaluation = EvaluationStatus.evaluated
        return self


class Claim(BaseModel):
    id: str
    statement: str
    section: str | None = None
    reported_values: list[str] = Field(default_factory=list)
    source_chunk_ids: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    checks: list[Check] = Field(default_factory=list)
    verdict: Verdict = Verdict.cannot
    rubric_label: RubricLabel = RubricLabel.cannot
    evaluation: EvaluationStatus = EvaluationStatus.not_evaluated
    confidence: Confidence = "low"
    reasoning: str = ""
    notes: str = ""

    @model_validator(mode="after")
    def _judged_claims_are_evaluated(self):
        if self.verdict is not Verdict.cannot:
            self.evaluation = EvaluationStatus.evaluated
        return self

    def sync_rubric(self) -> None:
        self.rubric_label = coerce_rubric_label(self.rubric_label, self.verdict)

    def claim_verdict(self) -> ClaimVerdict:
        return ClaimVerdict(verdict=self.verdict, rubric_label=self.rubric_label,
                            evaluation=self.evaluation, citations=self.citations,
                            notes=self.notes or self.reasoning)


def coerce_rubric_label(value, verdict: Verdict | str) -> RubricLabel:
    """Rubric has its own labels; enforce the mapping documented in README."""
    verdict = Verdict(verdict)
    if verdict is Verdict.supported:
        return RubricLabel.verified
    if verdict is Verdict.not_supported:
        return RubricLabel.contradicted
    if verdict is Verdict.partial:
        # Partial only maps to Contradicted when a sub-part was contradicted.
        raw = value.value if isinstance(value, RubricLabel) else str(value)
        return RubricLabel.contradicted if raw == RubricLabel.contradicted.value \
            else RubricLabel.cannot
    return RubricLabel.cannot


class Gap(BaseModel):
    kind: GapKind
    text: str
    citations: list[Citation] = Field(default_factory=list)


class Dossier(BaseModel):
    paper_id: str
    title: str
    lang: Literal["en", "es"] = "en"
    summary: str
    claims: list[Claim] = Field(default_factory=list)
    data_code_check: list[Check] = Field(default_factory=list)
    gaps: list[Gap] = Field(default_factory=list)
    questions: list[str] = Field(default_factory=list)
    recommendation: Recommendation = Recommendation.major
    confidence: Confidence = "low"
    justification: list[Citation] = Field(default_factory=list)
    identifiers: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    metadata: dict = Field(default_factory=dict)

    @field_validator("summary")
    @classmethod
    def _summary_len(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("summary is empty")
        if len(value.split()) > MAX_SUMMARY_WORDS:
            raise ValueError(f"summary exceeds {MAX_SUMMARY_WORDS} words")
        return value


def fit_summary(text: str, max_words: int = MAX_SUMMARY_WORDS) -> str:
    """Trim generated text to the hard schema limit without cutting mid-word."""
    words = text.split()
    if len(words) <= max_words:
        return text.strip()
    return " ".join(words[:max_words]).rstrip(" ,;:") + "."


def rubric_for(verdict: Verdict, has_contradiction: bool = False) -> RubricLabel:
    if verdict is Verdict.supported:
        return RubricLabel.verified
    if verdict is Verdict.not_supported:
        return RubricLabel.contradicted
    if verdict is Verdict.partial and has_contradiction:
        return RubricLabel.contradicted
    return RubricLabel.cannot


def parse_verdict(value: str) -> Verdict:
    """Be liberal on casing, strict on the four allowed outcomes."""
    clean = (value or "").strip().lower()
    for verdict in Verdict:
        if clean == verdict.value.lower():
            return verdict
    if clean.startswith("partial"):
        return Verdict.partial
    if clean.startswith("not") or clean.startswith("contradict"):
        return Verdict.not_supported
    if clean.startswith("support") or clean.startswith("verif"):
        return Verdict.supported
    return Verdict.cannot
