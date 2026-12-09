"""Pydantic contracts for every Phase-1 artifact.

The dossier is assembled from these objects; downstream code must never invent
fields outside this schema.

Changes vs. the previous version:
* One single Verdict -> RubricLabel mapping (`rubric_for`); `coerce_rubric_label`
  delegates to it, so the logic is no longer duplicated.
* `Claim.claim_type` (result / background / method / unknown).
* `Dossier` cannot carry a recommendation stronger than the conservative default
  unless `justification` holds at least one verified citation.
"""
from __future__ import annotations

from enum import Enum
from typing import Literal
from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator, model_validator

Confidence = Literal["low", "medium", "high"]
ClaimType = Literal["result", "background", "method", "unknown"]
MAX_SUMMARY_WORDS = 150
NO_EVIDENCE_LIMITATION = ("No verified citation supports a stronger recommendation; "
                          "the conservative default (Major revision, low confidence) is retained "
                          "for Accept/Reject calls.")





class NumericCheckResult(BaseModel):
    check_id: str
    claim_id: str | None = None
    description: str
    status: Literal[
        "passed",
        "failed",
        "calculated",
        "not_comparable",
        "not_available",
        "error"
    ]
    expected: Any = None
    observed: Any = None
    difference: float | None = None
    tolerance: float | None = None
    source_file: str | None = None
    source_location: dict[str, Any] = Field(default_factory=dict)
    explanation: str | None = None


class NumericVerification(BaseModel):
    status: Literal["completed", "not_available", "error"]
    summary: dict[str, int] = Field(default_factory=dict)
    checks: list[NumericCheckResult] = Field(default_factory=list)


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
    """Was the claim judged at all? Distinct from the verdicts."""

    not_evaluated = "Not evaluated"
    evaluated = "Evaluated"


class TextualSupport(str, Enum):
    supported = "Supported"
    partial = "Partially supported"
    contradicted = "Contradicted"
    not_found = "Not found"
    cannot = "Cannot be assessed"


class DataValidation(str, Enum):
    passed = "Passed"
    failed = "Failed"
    partial = "Partially passed"
    not_assessed = "Not assessed"
    cannot_run = "Cannot be run"


class ReproductionStatus(str, Enum):
    reproduced = "Reproduced"
    discrepancy = "Discrepancy detected"
    partial = "Partially reproduced"
    not_attempted = "Not attempted"
    not_possible = "Not possible"


class GapKind(str, Enum):
    documented = "documented_problem"
    missing = "missing_information"


class Recommendation(str, Enum):
    accept = "Accept"
    minor = "Minor revision"
    major = "Major revision"
    reject = "Reject"
    not_determined = "Not determined: no claim was assessed"


ValueRole = Literal[
    "estimate", "ci_low", "ci_high", "p_value", "n", "percent", "mean", "sd", "se", "other"
]
ClaimKind = Literal[
    "effect", "association", "performance", "descriptive", "methodological", "other"
]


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


class ReportedValue(BaseModel):
    """A number the paper reports, with a role so it is not a bare string."""

    role: ValueRole = "other"
    value: str
    unit: str = ""
    context: str = ""
    comparator: str = ""  # <, <=, =, >, >= when the paper reports a bound


class SubFinding(BaseModel):
    """Optional part of a verdict, for example a text/table inconsistency."""

    text: str
    citations: list[Citation] = Field(default_factory=list)
    contradicted: bool = False


class Check(BaseModel):
    name: str
    status: CheckStatus
    detail: str
    scope: Literal["ingestion", "verification"] = "ingestion"
    citations: list[Citation] = Field(default_factory=list)
    value: float | str | None = None
    expected: float | str | None = None
    tolerance: float | None = None


CheckResult = Check  # backwards-compatible name used by the renderer


def rubric_for(verdict: Verdict | str, has_contradiction: bool = False) -> RubricLabel:
    """The only place where a Verdict becomes one of the three rubric labels.

    "Partially supported" is Contradicted only when a sub-part was contradicted;
    otherwise it falls back to Cannot be assessed (the nuance lives in `reasoning`).
    """
    verdict = Verdict(verdict)
    if verdict is Verdict.supported:
        return RubricLabel.verified
    if verdict is Verdict.not_supported:
        return RubricLabel.contradicted
    if verdict is Verdict.partial and has_contradiction:
        return RubricLabel.contradicted
    return RubricLabel.cannot


def coerce_rubric_label(value, verdict: Verdict | str) -> RubricLabel:
    """Re-derive the rubric label; a previous 'Contradicted' is kept for partial verdicts."""
    raw = value.value if isinstance(value, RubricLabel) else str(value)
    return rubric_for(verdict, has_contradiction=(raw == RubricLabel.contradicted.value))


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
    claim_type: ClaimType = "unknown"
    claim_kind: str = ""
    reported_values: list[str] = Field(default_factory=list)
    values: list[ReportedValue] = Field(default_factory=list)
    source_chunk_ids: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    sub_findings: list[SubFinding] = Field(default_factory=list)
    checks: list[Check] = Field(default_factory=list)
    reanalyzed: bool = False  # True only when a value was recomputed from data/
    textual_support: TextualSupport = TextualSupport.cannot
    data_validation: DataValidation = DataValidation.not_assessed
    reproduction: ReproductionStatus = ReproductionStatus.not_attempted
    verification_reason: str = ""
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


class Gap(BaseModel):
    kind: GapKind
    text: str
    citations: list[Citation] = Field(default_factory=list)
    category: str = ""  # methodological|numerical_inconsistency|missing_*|parsing_limitation|unverified_claim
    claim_ids: list[str] = Field(default_factory=list)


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

    @model_validator(mode="after")
    def _recommendation_needs_evidence(self):
        """No assessed claim -> not determined. Strong calls need a verified citation."""
        evaluated = any(
            claim.evaluation is EvaluationStatus.evaluated for claim in self.claims)
        if not evaluated:
            self.recommendation = Recommendation.not_determined
            self.confidence = "low"
            return self
        cannot = sum(1 for claim in self.claims if claim.verdict is Verdict.cannot)
        majority_cannot = bool(self.claims) and cannot * 2 > len(self.claims)
        if not self.justification:
            if self.recommendation in {Recommendation.accept, Recommendation.reject}:
                self.recommendation = Recommendation.major
            # Minor stays Minor: absent justification alone never escalates to Major.
            self.confidence = "low"
            if NO_EVIDENCE_LIMITATION not in self.limitations:
                self.limitations.append(NO_EVIDENCE_LIMITATION)
            return self
        strong = self.recommendation in {Recommendation.accept, Recommendation.reject}
        if self.confidence == "high" and (majority_cannot or (strong and not self.justification)):
            self.confidence = "medium"
        if majority_cannot and self.confidence == "high":
            self.confidence = "medium"
        return self


def fit_summary(text: str, max_words: int = MAX_SUMMARY_WORDS) -> str:
    """Trim generated text to the hard schema limit without cutting mid-word."""
    words = text.split()
    if len(words) <= max_words:
        return text.strip()
    return " ".join(words[:max_words]).rstrip(" ,;:") + "."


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