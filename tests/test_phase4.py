"""Phase 4: adapters, methodology-aware checks, recomputation, code execution."""
from __future__ import annotations

import math

import pandas as pd
import pytest

from paper_auditor.checks.numeric import run_checks
from paper_auditor.checks.recompute import run_recompute_checks
from paper_auditor.config import Config
from paper_auditor.ingest.code import execute_script, inspect_script, ingest_code
from paper_auditor.ingest.supplements import ingest_supplements
from paper_auditor.schema import (CheckStatus, Chunk, Citation, Claim,
                                  EvaluationStatus, ReportedValue, RubricLabel,
                                  Verdict)
from paper_auditor.verification import apply_verification
from review import run_review

QUOTE = "the reported result was stated here"


def _chunk(text, cid="demo:p1:sresults:c1"):
    return Chunk(id=cid, paper_id="demo", kind="text", text=text, page=1, section="Results")


def _claim(values, text="The reported result was stated here in this study."):
    return Claim(id="C1", statement=text, verdict=Verdict.supported,
                 rubric_label=RubricLabel.verified,
                 evaluation=EvaluationStatus.evaluated,
                 citations=[Citation(chunk_id="demo:p1:sresults:c1", quote=QUOTE)],
                 values=values)


def _folder(tmp_path, csv_text="age,score\n20,1\n30,2\n40,3\n"):
    folder = tmp_path / "paper"
    (folder / "data").mkdir(parents=True)
    (folder / "data" / "cohort.csv").write_text(csv_text, encoding="utf-8")
    return folder


# --- Part A: corrupted / missing dependency / missing dataset ---

def test_corrupted_xlsx_is_unreadable_with_error(tmp_path):
    folder = tmp_path / "paper"
    (folder / "data").mkdir(parents=True)
    (folder / "data" / "bad.xlsx").write_bytes(b"not a workbook")
    files = [{"path": "data/bad.xlsx", "size": 14, "category": "data"}]
    _, profiles = ingest_supplements("demo", folder, files=files)
    assert profiles[0]["status"] == "unreadable"
    assert profiles[0]["error"]


def test_corrupted_parquet_is_unreadable_with_error(tmp_path):
    pytest.importorskip("pyarrow")
    folder = tmp_path / "paper"
    (folder / "data").mkdir(parents=True)
    (folder / "data" / "bad.parquet").write_bytes(b"not parquet")
    files = [{"path": "data/bad.parquet", "size": 11, "category": "data"}]
    _, profiles = ingest_supplements("demo", folder, files=files)
    assert profiles[0]["status"] == "unreadable"
    assert profiles[0]["error"]


def test_missing_xls_dependency_is_distinguished_from_corruption(tmp_path, monkeypatch):
    def _boom(*args, **kwargs):
        raise ImportError("No module named 'xlrd'")

    monkeypatch.setattr(pd, "read_excel", _boom)
    folder = tmp_path / "paper"
    (folder / "data").mkdir(parents=True)
    (folder / "data" / "old.xls").write_bytes(b"fake")
    files = [{"path": "data/old.xls", "size": 4, "category": "data"}]
    _, profiles = ingest_supplements("demo", folder, files=files)
    assert profiles[0]["status"] == "unreadable"
    assert "missing optional dependency" in profiles[0]["reason"]
    assert "xlrd" in profiles[0]["reason"]


def test_missing_dataset_yields_no_profiles(tmp_path):
    folder = tmp_path / "paper"
    folder.mkdir()
    chunks, profiles = ingest_supplements("demo", folder, files=[])
    assert chunks == [] and profiles == []


# --- Part B: recomputation from supplied data ---

def test_recompute_mean_matches_and_marks_reanalyzed(tmp_path):
    folder = _folder(tmp_path)
    chunk = _chunk("The mean age was reported in this cohort study here now.")
    claim = _claim([ReportedValue(role="mean", value="30", context="mean age years")],
                   text="The mean age was 30 years in this cohort.")
    claim.citations = [Citation(chunk_id=chunk.id, quote="mean age was reported")]
    checks, _ = run_recompute_checks(
        [claim], [chunk], folder,
        files=[{"path": "data/cohort.csv", "size": 20, "category": "data"}])
    assert checks[0].status is CheckStatus.passed
    assert claim.reanalyzed is True
    assert "dataset=data/cohort.csv" in checks[0].detail
    apply_verification(claim)
    assert claim.reproduction.value == "Reproduced"


def test_recompute_discrepancy_is_failed_and_not_rubric_verified(tmp_path):
    folder = _folder(tmp_path)
    chunk = _chunk("The mean age was reported in this cohort study here now.")
    claim = _claim([ReportedValue(role="mean", value="35", context="mean age years")],
                   text="The mean age was 35 years in this cohort.")
    claim.citations = [Citation(chunk_id=chunk.id, quote="mean age was reported")]
    checks, _ = run_recompute_checks(
        [claim], [chunk], folder,
        files=[{"path": "data/cohort.csv", "size": 20, "category": "data"}])
    assert checks[0].status is CheckStatus.failed
    claim.checks.extend(checks)  # review.py attaches checks before verifying
    apply_verification(claim)
    assert claim.reproduction.value == "Discrepancy detected"
    assert claim.rubric_label.value == "Contradicted"


def test_recompute_ambiguous_columns_is_cannot_run(tmp_path):
    folder = _folder(tmp_path, "age,age_years\n20,20\n30,30\n40,40\n")
    chunk = _chunk("The mean age was reported in this cohort study here now.")
    claim = _claim([ReportedValue(role="mean", value="30", context="mean age years")],
                   text="The mean age was 30 years in this cohort.")
    claim.citations = [Citation(chunk_id=chunk.id, quote="mean age was reported")]
    checks, _ = run_recompute_checks(
        [claim], [chunk], folder,
        files=[{"path": "data/cohort.csv", "size": 30, "category": "data"}])
    assert checks[0].status is CheckStatus.cannot_run
    assert claim.reanalyzed is False


def test_ci_level_99_is_used_not_default_95():
    text = "The effect was 2.0 (99% CI 1.2 to 3.3), p = 0.0004 in this analysis."
    chunk = _chunk(text)
    claim = _claim([ReportedValue(role="estimate", value="2.0", context="odds ratio"),
                    ReportedValue(role="ci_low", value="1.2"),
                    ReportedValue(role="ci_high", value="3.3"),
                    ReportedValue(role="p_value", value="0.0004")], text=text)
    claim.citations = [Citation(chunk_id=chunk.id, quote="effect was 2.0")]
    checks, _ = run_checks([claim], [chunk])
    target = next(c for c in checks if c.name == "ci_vs_p_value")
    assert "CI level=99%" in target.detail
    assert target.status is CheckStatus.passed


def test_correlation_and_regression_checks_are_gated_by_method():
    r, n = 0.5, 102
    t = r * math.sqrt((n - 2) / (1 - r * r))
    p_corr = 2 * (1 - 0.5 * (1 + math.erf(abs(t) / math.sqrt(2))))
    text = "The correlation between scores was 0.5 with n = 102 in this sample."
    chunk = _chunk(text)
    claim = _claim([ReportedValue(role="estimate", value="0.5",
                                  context="correlation between scores"),
                    ReportedValue(role="n", value="102"),
                    ReportedValue(role="p_value", value=repr(p_corr))], text=text)
    claim.citations = [Citation(chunk_id=chunk.id, quote="correlation between scores")]
    checks, _ = run_checks([claim], [chunk])
    target = next(c for c in checks if c.name == "correlation_vs_p")
    assert target.status is CheckStatus.passed
    assert "Pearson correlation" in target.detail

    text2 = "The treatment coefficient was 2.0 (SE 1.0, p = 0.046) in the model."
    chunk2 = _chunk(text2, "demo:p2:sresults:c1")
    claim2 = _claim([ReportedValue(role="estimate", value="2.0",
                                   context="treatment coefficient"),
                     ReportedValue(role="se", value="1.0",
                                   context="treatment coefficient"),
                     ReportedValue(role="p_value", value="0.046")], text=text2)
    claim2.citations = [Citation(chunk_id="demo:p2:sresults:c1",
                                 quote="treatment coefficient was 2.0")]
    checks2, _ = run_checks([claim2], [chunk2])
    target2 = next(c for c in checks2 if c.name == "regression_t_vs_p")
    assert target2.status is CheckStatus.passed
    assert "regression coefficient" in target2.detail


# --- Part C: code inspection and opt-in execution ---

def test_inspect_script_finds_dependencies_and_files():
    info = inspect_script(
        "import pandas as pd\nimport numpy\ndf = pd.read_csv('data/in.csv')\n"
        "df.to_csv('out/result.csv')\n", ".py")
    assert info["dependencies"] == ["numpy", "pandas"]
    assert info["inputs"] == ["data/in.csv"]
    assert info["outputs"] == ["out/result.csv"]


def test_execute_script_success_and_failure(tmp_path):
    ok = tmp_path / "ok.py"
    ok.write_text("print('hello')\n", encoding="utf-8")
    result = execute_script(ok, tmp_path, timeout_s=30)
    assert result["status"] == "executed" and "hello" in result["stdout"]

    bad = tmp_path / "bad.py"
    bad.write_text("raise SystemExit(3)\n", encoding="utf-8")
    result = execute_script(bad, tmp_path, timeout_s=30)
    assert result["status"] == "failed" and result["exit_code"] == 3


def test_code_execution_is_opt_in_only(tmp_path):
    assert Config().allow_code_execution is False
    folder = tmp_path / "paper"
    (folder / "code").mkdir(parents=True)
    (folder / "code" / "analysis.py").write_text("print('ran')\n", encoding="utf-8")
    (folder / "README.md").write_text("# Study\n\nA result was reported.\n", encoding="utf-8")
    chunks, scripts = ingest_code("demo", folder)
    assert scripts and scripts[0]["dependencies"] == []
    cfg = Config(lang="en", out_dir=tmp_path / "out", no_llm=True,
                 allow_code_execution=True)
    dossier, _ = run_review(folder, cfg=cfg)
    code_check = next(c for c in dossier.data_code_check if c.name == "code")
    assert code_check.status is CheckStatus.passed
    assert "1 ran" in code_check.detail
