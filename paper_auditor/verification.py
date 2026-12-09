"""Four-dimension claim verification: deterministic rules over recorded checks.

Textual support (LLM judge + verified citations), data validation (pure-code
checks with formulas), independent reproduction (recomputation from data) and
the overall verdict are recorded separately. No claim becomes Verified from
textual evidence alone, and missing data/code never yields Contradicted.
"""
from __future__ import annotations

from .schema import (CheckStatus, Claim, DataValidation, EvaluationStatus,
                     ReproductionStatus, RubricLabel, TextualSupport, Verdict)


def _textual(claim: Claim) -> TextualSupport:
    if claim.verdict is Verdict.supported:
        return TextualSupport.supported
    if claim.verdict is Verdict.partial:
        return TextualSupport.partial
    if claim.verdict is Verdict.not_supported:
        return TextualSupport.contradicted
    if claim.evaluation is EvaluationStatus.evaluated and not claim.citations:
        return TextualSupport.not_found
    return TextualSupport.cannot


def _data(claim: Claim) -> tuple[DataValidation, int]:
    checks = [check for check in claim.checks if check.scope == "verification"]
    failed = sum(1 for check in checks
                 if check.status is CheckStatus.failed and check.citations)
    passed = sum(1 for check in checks if check.status is CheckStatus.passed)
    cannot = sum(1 for check in checks
                 if check.status in {CheckStatus.cannot_run, CheckStatus.not_applicable})
    if failed:
        return DataValidation.failed, failed
    if passed and cannot:
        return DataValidation.partial, passed
    if passed:
        return DataValidation.passed, passed
    if checks:
        return DataValidation.cannot_run, 0
    return DataValidation.not_assessed, 0


def apply_verification(claim: Claim) -> Claim:
    """Derive the three dimensions, combine them deterministically, record why."""
    claim.textual_support = _textual(claim)
    claim.data_validation, passed_checks = _data(claim)
    recomputed = [check for check in claim.checks if check.name == "data_recomputation"]
    if any(check.status is CheckStatus.failed and check.citations for check in recomputed):
        claim.reproduction = ReproductionStatus.discrepancy
    elif claim.reanalyzed:
        claim.reproduction = ReproductionStatus.reproduced
    else:
        claim.reproduction = ReproductionStatus.not_attempted
    dims = (f"textual={claim.textual_support.value}; "
            f"data={claim.data_validation.value} ({passed_checks} passed check(s)); "
            f"reproduction={claim.reproduction.value}")
    has_citations = bool(claim.citations)
    contradicted_by_text = (claim.textual_support is TextualSupport.contradicted
                            and has_citations)
    if (contradicted_by_text or claim.data_validation is DataValidation.failed
            or claim.reproduction is ReproductionStatus.discrepancy):
        claim.rubric_label = RubricLabel.contradicted
        claim.verification_reason = f"Contradicted: {dims}; contradicting evidence recorded."
    elif (claim.textual_support is TextualSupport.supported
          and (claim.data_validation is DataValidation.passed
               or claim.reproduction is ReproductionStatus.reproduced)):
        claim.rubric_label = RubricLabel.verified
        claim.verification_reason = (f"Verified: {dims}; textual support plus "
                                     "passed data validation or reproduction.")
    else:
        claim.rubric_label = RubricLabel.cannot
        claim.verification_reason = (
            f"Cannot be assessed: {dims}; textual support alone never verifies, "
            "and missing data/code is uncertainty, not contradiction.")
    return claim
