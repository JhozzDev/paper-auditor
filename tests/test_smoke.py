"""End-to-end Phase-1 smoke tests: always a valid dossier, no LLM calls."""
from __future__ import annotations

import json

import pytest

from paper_auditor.dossier import render_markdown
from paper_auditor.schema import CheckStatus, Dossier, Recommendation, Verdict
from review import run_review


def _make_pdf(path):
    pymupdf = pytest.importorskip("pymupdf")

    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)

    def put(y, text, size=10, height=90):
        rect = pymupdf.Rect(50, y, 545, y + height)
        assert page.insert_textbox(rect, text, fontsize=size) >= 0

    put(40, "A genotype score and incident type 2 diabetes", size=14, height=40)
    put(95, "Abstract", size=12, height=24)
    put(125, "A genotype score was associated with incident type 2 diabetes "
             "(HR 1.12, 95% CI 1.05-1.20, p = 0.003; n = 1,200).")
    put(235, "Methods", size=12, height=24)
    put(265, "We followed 1,200 adults for 10 years and measured 20 variants.")
    put(355, "Results", size=12, height=24)
    put(385, "The score improved discrimination over clinical risk factors (AUC 0.91).")
    put(475, "Table 1. Baseline characteristics of the 1,200 participants.")
    doc.set_metadata({"title": "Synthetic Phase 1 Paper", "author": "test"})
    doc.save(str(path))
    doc.close()


def _assert_valid_dossier(out_dir):
    json_path = out_dir / "dossier.json"
    md_path = out_dir / "dossier.md"
    assert json_path.is_file()
    assert md_path.is_file()
    data = json.loads(json_path.read_text(encoding="utf-8"))
    dossier = Dossier.model_validate(data)
    assert len(dossier.summary.split()) <= 150
    assert len(dossier.claims) >= 1
    assert all(claim.verdict is Verdict.cannot for claim in dossier.claims)
    assert all(claim.rubric_label.value == "Cannot be assessed"
               for claim in dossier.claims)
    assert dossier.recommendation is Recommendation.not_determined
    assert dossier.confidence == "low"
    markdown = md_path.read_text(encoding="utf-8")
    for heading in ["## Summary", "## Main claims", "## Evidence check",
                    "## Data and code check", "## Reporting gaps",
                    "## Questions for the authors", "## Recommendation"]:
        assert heading in markdown
    return dossier


def test_synthetic_paper_end_to_end_without_llm(tmp_path):
    folder = tmp_path / "Phase I Synthetic"
    (folder / "data").mkdir(parents=True)
    (folder / "code").mkdir()
    _make_pdf(folder / "paper.pdf")
    (folder / "README.md").write_text(
        "# Synthetic Phase 1 paper\n\nA minimal folder for the smoke test.\n",
        encoding="utf-8")
    (folder / "data" / "cohort.csv").write_text(
        "participant,score,event\n1,0.4,0\n2,0.8,1\n3,0.6,1\n", encoding="utf-8")
    (folder / "code" / "analysis.py").write_text(
        "import pandas as pd\n\ndf = pd.read_csv('data/cohort.csv')\n"
        "print(df['event'].mean())\n", encoding="utf-8")

    dossier, paths = run_review(folder, out_dir=tmp_path / "outputs")
    parsed = _assert_valid_dossier(tmp_path / "outputs" / dossier.paper_id)
    assert parsed.paper_id == dossier.paper_id
    assert dossier.metadata["chunk_count"] > 0
    assert dossier.metadata["pdf"]["reader"] in {"pymupdf", "pdfplumber"}
    kinds = dossier.metadata["chunk_kinds"]
    assert kinds.get("text", 0) >= 1
    assert kinds.get("sheet", 0) >= 1
    assert kinds.get("code", 0) >= 1
    checks = {check.name: check for check in dossier.data_code_check}
    assert checks["pdf_text"].status is CheckStatus.passed
    assert checks["tables_figures"].status is CheckStatus.passed
    assert checks["data_supplements"].status is CheckStatus.passed
    assert checks["code"].status is CheckStatus.cannot_run
    assert all(claim.citations for claim in dossier.claims)
    assert all(claim.citations[0].location for claim in dossier.claims)
    assert not any("duplicate chunk id" in error
                   for error in dossier.metadata["stage_errors"])
    assert render_markdown(dossier).startswith("# Audit dossier")


def test_folder_without_pdf_still_produces_valid_dossier(tmp_path):
    folder = tmp_path / "Readme Only"
    folder.mkdir()
    (folder / "README.md").write_text(
        "# A study without a PDF\n\n"
        "The treatment reduced the primary endpoint by 20% (p = 0.01, n = 80).\n",
        encoding="utf-8")
    dossier, _ = run_review(folder, out_dir=tmp_path / "outputs")
    _assert_valid_dossier(tmp_path / "outputs" / dossier.paper_id)
    checks = {check.name: check for check in dossier.data_code_check}
    assert checks["pdf_text"].status is CheckStatus.cannot_run
    assert "paper.pdf" in checks["inventory"].detail
    assert not any("paper.pdf" in question for question in dossier.questions)


def test_missing_folder_does_not_crash(tmp_path):
    dossier, paths = run_review(tmp_path / "does-not-exist", out_dir=tmp_path / "outputs")
    assert dossier.paper_id == "does-not-exist"
    _assert_valid_dossier(tmp_path / "outputs" / dossier.paper_id)
    assert paths["json"].endswith("dossier.json")
