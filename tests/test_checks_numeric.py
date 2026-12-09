"""Pure-code numeric checks: rounding tolerance, ambiguity and no hard failures."""
from __future__ import annotations

from paper_auditor.checks.numeric import run_checks
from paper_auditor.schema import CheckStatus, Chunk, Citation, Claim, ReportedValue


QUOTE = "Of 2377 subjects, 255 (10.7%) developed diabetes during follow-up"


def _claim(text: str = QUOTE, *values: ReportedValue) -> Claim:
    return Claim(id="C1", statement=text,
                 values=list(values),
                 citations=[Citation(chunk_id="demo:p1:sresults:c1", quote=text)])


def _chunks(text: str = QUOTE) -> list[Chunk]:
    return [Chunk(id="demo:p1:sresults:c1", paper_id="demo", kind="text",
                  text=text, page=1, section="Results")]


def _run(claim, text=QUOTE):
    return run_checks([claim], _chunks(text))


def _status(checks, name):
    return next((check.status for check in checks if check.name == name), None)


def test_percent_correct_and_incorrect():
    good = _claim(QUOTE,
                  ReportedValue(role="n", value="255"),
                  ReportedValue(role="n", value="2377"),
                  ReportedValue(role="percent", value="10.7"))
    assert _status(_run(good)[0], "percent_vs_count") is CheckStatus.passed
    bad = _claim(QUOTE,
                 ReportedValue(role="n", value="255"),
                 ReportedValue(role="n", value="2377"),
                 ReportedValue(role="percent", value="12.0"))
    assert _status(_run(bad)[0], "percent_vs_count") is CheckStatus.failed


def test_sum_parts_that_do_not_match():
    text = "The groups were 3 + 4 = 9 participants in total"
    claim = _claim(text)
    checks, _ = _run(claim, text)
    assert _status(checks, "sum_parts_vs_total") is CheckStatus.failed
    assert "parts=[3, 4]" in next(c.detail for c in checks if c.name == "sum_parts_vs_total")


def test_or_with_symmetric_ci_and_coherent_p():
    text = "The odds ratio was 1.12 (95% CI 1.07 to 1.17, p < 0.001)"
    claim = _claim(text,
                   ReportedValue(role="estimate", value="1.12", context="odds ratio"),
                   ReportedValue(role="ci_low", value="1.07"),
                   ReportedValue(role="ci_high", value="1.17"),
                   ReportedValue(role="p_value", value="0.001", comparator="<"))
    checks, _ = _run(claim, text)
    assert _status(checks, "estimate_vs_ci") is CheckStatus.passed
    assert _status(checks, "ci_vs_p_value") is CheckStatus.passed


def test_or_with_incoherent_p():
    text = "The odds ratio was 1.12 (95% CI 1.07 to 1.17, p = 0.90)"
    claim = _claim(text,
                   ReportedValue(role="estimate", value="1.12", context="odds ratio"),
                   ReportedValue(role="ci_low", value="1.07"),
                   ReportedValue(role="ci_high", value="1.17"),
                   ReportedValue(role="p_value", value="0.90", comparator="="))
    checks, _ = _run(claim, text)
    assert _status(checks, "ci_vs_p_value") is CheckStatus.failed


def test_rounding_difference_within_tolerance():
    text = "255 (10.7%) of 2377 subjects developed diabetes"
    claim = _claim(text,
                   ReportedValue(role="percent", value="10.7"),
                   ReportedValue(role="n", value="255"),
                   ReportedValue(role="n", value="2377"))
    checks, _ = _run(claim, text)
    check = next((c for c in checks if c.name == "percent_vs_count"), None)
    assert check is not None and check.status is CheckStatus.passed
    assert check.tolerance and check.tolerance > 0


def test_ambiguous_definitions_do_not_accuse_authors():
    text = "Approximately 12.0% of 2377 adjusted subjects developed diabetes"
    claim = _claim(text,
                   ReportedValue(role="percent", value="12.0"),
                   ReportedValue(role="n", value="2377"))
    checks, _ = _run(claim, text)
    check = next((c for c in checks if c.name == "percent_vs_count"), None)
    assert check is not None and check.status is CheckStatus.cannot_run
    assert "definitions may differ" in check.detail


def test_text_without_numbers_produces_no_checks():
    text = "The authors described the study design in detail"
    checks, indexed = _run(_claim(text), text)
    assert checks == [] and indexed == {}


def test_numeric_never_raises():
    claim = _claim("nonsense ± — values",
                   ReportedValue(role="p_value", value="not-a-number"),
                   ReportedValue(role="mean", value=""),
                   ReportedValue(role="sd", value="abc", context="g1"),
                   ReportedValue(role="n", value=""))
    checks, indexed = _run(claim, "nonsense ± — values")
    assert all(check.status in set(CheckStatus) for check in checks)
    assert indexed.get("C1", []) == checks
    assert all("formula" in check.detail or "definitions may differ" in check.detail
               for check in checks)
