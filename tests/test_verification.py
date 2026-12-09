"""Four-dimension verification: textual alone never verifies; absence != contradiction."""
from __future__ import annotations

from paper_auditor.schema import (Check, CheckStatus, Citation, Claim,
                                  DataValidation, EvaluationStatus,
                                  ReproductionStatus, RubricLabel, TextualSupport,
                                  Verdict)
from paper_auditor.verification import apply_verification

CITE = Citation(chunk_id="demo:p1:c1", quote="the result was reported")


def _claim(verdict=Verdict.supported, evaluated=True, with_cite=True, checks=(),
           reanalyzed=False):
    return Claim(
        id="C1", statement="The treatment improved the outcome.",
        verdict=verdict, rubric_label=RubricLabel.verified,
        evaluation=EvaluationStatus.evaluated if evaluated else EvaluationStatus.not_evaluated,
        citations=[CITE] if with_cite else [], checks=list(checks),
        reanalyzed=reanalyzed)


def _check(status, cited=True):
    return Check(name="percent_vs_count", status=status, scope="verification",
                 detail="formula x = 100*n/N", citations=[CITE] if cited else [])


def test_textually_supported_but_untested_is_not_verified():
    claim = apply_verification(_claim())
    assert claim.textual_support is TextualSupport.supported
    assert claim.data_validation is DataValidation.not_assessed
    assert claim.reproduction is ReproductionStatus.not_attempted
    assert claim.rubric_label is RubricLabel.cannot
    assert "textual=Supported" in claim.verification_reason


def test_supported_plus_passed_data_check_is_verified():
    claim = apply_verification(_claim(checks=[_check(CheckStatus.passed)]))
    assert claim.data_validation is DataValidation.passed
    assert claim.rubric_label is RubricLabel.verified


def test_successfully_reproduced_result_is_verified():
    claim = apply_verification(_claim(reanalyzed=True))
    assert claim.reproduction is ReproductionStatus.reproduced
    assert claim.rubric_label is RubricLabel.verified


def test_contradictory_numerical_evidence_is_contradicted():
    claim = apply_verification(_claim(checks=[_check(CheckStatus.failed)]))
    assert claim.data_validation is DataValidation.failed
    assert claim.rubric_label is RubricLabel.contradicted


def test_failed_check_without_citation_does_not_contradict():
    claim = apply_verification(_claim(checks=[_check(CheckStatus.failed, cited=False)]))
    assert claim.data_validation is not DataValidation.failed
    assert claim.rubric_label is not RubricLabel.contradicted


def test_missing_dataset_or_code_is_uncertainty_not_contradiction():
    claim = apply_verification(_claim(checks=[_check(CheckStatus.cannot_run)]))
    assert claim.data_validation is DataValidation.cannot_run
    assert claim.rubric_label is RubricLabel.cannot


def test_partially_supported_text_never_verifies():
    claim = apply_verification(_claim(verdict=Verdict.partial,
                                      checks=[_check(CheckStatus.passed)]))
    assert claim.textual_support is TextualSupport.partial
    assert claim.rubric_label is RubricLabel.cannot


def test_insufficient_evidence_when_evaluated_without_citations():
    claim = apply_verification(_claim(verdict=Verdict.cannot, with_cite=False))
    assert claim.textual_support is TextualSupport.not_found
    assert claim.rubric_label is RubricLabel.cannot


def test_partially_passed_data_is_not_enough_for_verified():
    claim = apply_verification(_claim(checks=[_check(CheckStatus.passed),
                                              _check(CheckStatus.cannot_run)]))
    assert claim.data_validation is DataValidation.partial
    assert claim.rubric_label is RubricLabel.cannot


def test_textually_contradicted_claim_is_contradicted():
    claim = apply_verification(_claim(verdict=Verdict.not_supported,
                                      checks=[_check(CheckStatus.passed)]))
    assert claim.textual_support is TextualSupport.contradicted
    assert claim.rubric_label is RubricLabel.contradicted


def test_unevaluated_claim_stays_cannot_assessed():
    claim = apply_verification(_claim(verdict=Verdict.cannot, evaluated=False,
                                      with_cite=False))
    assert claim.textual_support is TextualSupport.cannot
    assert claim.rubric_label is RubricLabel.cannot
    assert claim.verification_reason.startswith("Cannot be assessed:")
