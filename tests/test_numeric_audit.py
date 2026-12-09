"""Pure-code numeric checks: verified quotes, cannot_run on missing evidence."""
from __future__ import annotations

from paper_auditor.numeric_audit import run_numeric_audit
from paper_auditor.schema import CheckStatus, Chunk, Citation, Claim, ReportedValue, Verdict
from paper_auditor.verify_citations import verify_citations


def _claim(role: str = "other", value: str = "") -> Claim:
    quote = "genotype score was 0.90 (p = 0.01) among 120 adults"
    return Claim(id="C1", statement=quote, verdict=Verdict.cannot,
                 values=[ReportedValue(role=role, value=value)],
                 citations=[Citation(chunk_id="demo:p1:sresults:c1", quote=quote)])


def _chunks() -> list[Chunk]:
    return [Chunk(id="demo:p1:sresults:c1", paper_id="demo", kind="text",
                  text="The genotype score was 0.90 (p = 0.01) among 120 adults.",
                  page=1, section="Results"),
            Chunk(id="demo:file:cohort.csv:profile:cohort", paper_id="demo", kind="sheet",
                  text="[cohort] 120 rows x 3 columns. Columns: score, event, group.",
                  file="cohort.csv", meta={"rows": 120})]


def _by_name(checks):
    return {check.name: check for check in checks}


def test_reported_values_traceable_and_cited():
    checks = _by_name(run_numeric_audit([_claim(role="estimate", value="0.90")], _chunks()))
    check = checks["numeric_values_traceable"]
    assert check.status is CheckStatus.passed
    assert check.citations
    valid, _ = verify_citations(check.citations, {c.id: c for c in _chunks()})
    assert valid == check.citations


def test_invented_value_is_failed_not_assumed():
    checks = _by_name(run_numeric_audit([_claim(role="estimate", value="9.99")], _chunks()))
    assert checks["numeric_values_traceable"].status is CheckStatus.failed


def test_cannot_run_without_data_profile():
    checks = _by_name(run_numeric_audit([_claim(role="n", value="120")],
                                        [_chunks()[0]]))
    check = checks["sample_size_vs_data_profile"]
    assert check.status is CheckStatus.cannot_run
    assert "No readable tabular profile" in check.detail


def test_ci_order_and_ranges_are_checked_in_code():
    claim = _claim(role="estimate", value="0.90")
    claim.values += [ReportedValue(role="ci_low", value="0.95"),
                     ReportedValue(role="ci_high", value="0.99"),
                     ReportedValue(role="p_value", value="1.4"),
                     ReportedValue(role="percent", value="120")]
    checks = _by_name(run_numeric_audit([claim], _chunks()))
    assert checks["confidence_interval_order"].status is CheckStatus.failed
    assert checks["p_value_range"].status is CheckStatus.failed
    assert checks["percent_range"].status is CheckStatus.failed


def test_bad_value_never_aborts_the_review():
    claim = _claim(role="p_value", value="not a number")
    checks = run_numeric_audit([claim], _chunks())
    assert len(checks) == 6
    assert all(check.status in set(CheckStatus) for check in checks)


def test_comparator_is_preserved():
    value = ReportedValue(role="p_value", value="0.01", comparator="<")
    assert value.comparator == "<"
