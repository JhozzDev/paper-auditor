"""Scanned-PDF diagnostics never turn missing text into verdicts."""
from __future__ import annotations

import pytest

from paper_auditor.ingest.pdf import extract_pdf_chunks
from paper_auditor.schema import EvaluationStatus, Verdict
from review import run_review


def _scanned_pdf(path):
    pymupdf = pytest.importorskip("pymupdf")
    source = pymupdf.open()
    page = source.new_page(width=595, height=842)
    page.draw_rect(pymupdf.Rect(20, 20, 575, 822), color=(0, 0, 0), fill=(0.85, 0.85, 0.85))
    png = page.get_pixmap(dpi=72).tobytes("png")
    doc = pymupdf.open()
    target = doc.new_page(width=595, height=842)
    target.insert_image(pymupdf.Rect(20, 20, 575, 822), pixmap=pymupdf.Pixmap(png))
    doc.save(str(path))
    doc.close()
    source.close()


def test_scanned_pdf_reports_page_diagnostics(tmp_path):
    path = tmp_path / "scanned.pdf"
    _scanned_pdf(path)
    _, info = extract_pdf_chunks("demo", path)
    assert info["chars_total"] == 0
    assert info["pages_with_text"] == 0
    assert info["pages_scanned"] == 1
    assert info["scanned"] is True
    assert info["page_stats"][0]["images"] >= 1
    assert info["page_stats"][0]["scanned"] is True


def test_scanned_pdf_degrades_without_verdicts(tmp_path):
    folder = tmp_path / "Scanned Paper"
    folder.mkdir()
    _scanned_pdf(folder / "paper.pdf")
    out_dir = tmp_path / "out"
    dossier, _ = run_review(folder, out_dir=out_dir)
    assert any("PDF has little or no extractable text (scanned)" in item
               for item in dossier.limitations)
    assert all(claim.verdict is Verdict.cannot for claim in dossier.claims)
    assert all(claim.evaluation is EvaluationStatus.not_evaluated for claim in dossier.claims)
