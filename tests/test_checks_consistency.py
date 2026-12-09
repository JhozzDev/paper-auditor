"""Consistency across sections: verified quotes, ambiguity, no false accusations."""
from __future__ import annotations

from paper_auditor.checks.consistency import run_consistency_checks
from paper_auditor.schema import CheckStatus, Chunk, Citation, Claim, ReportedValue
from paper_auditor.verify_citations import verify_citations


ABSTRACT = "The genotype score was 1.12 (HR) in this cohort of adults."
RESULTS = "The genotype score was 1.12 (HR) in this cohort of adults."


def _chunks(results_text=RESULTS):
    return [Chunk(id="demo:p1:sabstract:c1", paper_id="demo", kind="text",
                  text=ABSTRACT, page=1, section="Abstract"),
            Chunk(id="demo:p5:sresults:c1", paper_id="demo", kind="text",
                  text=results_text, page=5, section="Results")]


def _claim(value="1.12"):
    return Claim(id="C1", statement="The genotype score was associated with diabetes.",
                 source_chunk_ids=["demo:p1:sabstract:c1"],
                 values=[ReportedValue(role="estimate", value=value,
                                       context="genotype score cohort adults")],
                 citations=[Citation(chunk_id="demo:p1:sabstract:c1",
                                     quote="genotype score was 1.12")])


def _run(chunks):
    checks, indexed = run_consistency_checks([_claim()], chunks)
    return checks, indexed["C1"]


def test_consistent_number_across_sections_is_passed():
    chunks = _chunks()
    checks, by_claim = _run(chunks)
    assert checks and by_claim == checks
    check = checks[0]
    assert check.status is CheckStatus.passed
    valid, _ = verify_citations(check.citations, {c.id: c for c in chunks})
    assert valid == check.citations
    assert "1.12" in check.detail and "formula" in check.detail


def test_discordant_number_is_failed_with_evidence():
    checks, _ = _run(_chunks("The genotype score was 1.20 (HR) in this cohort of adults."))
    assert checks[0].status is CheckStatus.failed
    assert "definitions may differ" not in checks[0].detail


def test_ci_bound_is_cannot_run_not_failed():
    checks, _ = _run(_chunks(
        "The genotype score was 1.62 (95% confidence interval [CI], 1.14 to 2.29), "
        "and the odds ratio for the development of diabetes in the high-score group."))
    assert checks[0].status is CheckStatus.cannot_run
    assert "definitions may differ" in checks[0].detail


def test_range_endpoint_is_cannot_run_not_failed():
    claim = _claim(value="12%")
    checks, indexed = run_consistency_checks([claim], _chunks(
        "The genotype score was associated with a very modest increase in this cohort; "
        "the genotype score was 5 to 37% higher in the relative odds per allele."))
    assert checks[0].status is CheckStatus.cannot_run
    assert "definitions may differ" in checks[0].detail


def test_ambiguous_definition_is_cannot_run():
    checks, _ = _run(_chunks("Approximately 1.20 (HR) for the genotype in this cohort."))
    assert checks[0].status is CheckStatus.cannot_run
    assert "definitions may differ" in checks[0].detail


def test_text_without_numbers_produces_no_checks():
    claim = Claim(id="C1", statement="The authors described the design in detail.",
                  citations=[Citation(chunk_id="demo:p1:sabstract:c1",
                                      quote="described the design in detail")])
    checks, indexed = run_consistency_checks([claim], _chunks())
    assert checks == [] and indexed == {}


def test_consistency_never_raises():
    claim = _claim("not a number")
    claim.values[0].context = "???"
    checks, indexed = run_consistency_checks([claim], _chunks("± — weird — text"))
    assert all(check.status in set(CheckStatus) for check in checks)
    assert indexed.get("C1", []) == checks
