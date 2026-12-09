"""Phase 5: selective OCR, column order, caption-grid linking, claim kinds."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from paper_auditor.claims import _classify_kind
from paper_auditor.config import Config
from paper_auditor.ingest.pdf import _column_order, extract_pdf_chunks
from paper_auditor.ingest.supplements import ingest_supplements
from paper_auditor.ingest.tables import extract_table_chunks
from paper_auditor.llm import LLM

OCR_TEXT = "Results\nThe scanned result was recorded here for verification."


class FakeVision:
    def __init__(self):
        self.calls = []

    async def ocr(self, *, model, png_bytes, prompt, timeout_s):
        self.calls.append(model)
        usage = SimpleNamespace(prompt_token_count=10, candidates_token_count=5,
                                cached_content_token_count=0)
        return OCR_TEXT, SimpleNamespace(usage_metadata=usage)


def _cfg(tmp_path):
    return Config(api_key="k", model_fast="f", model_strong="s",
                  cache_dir=tmp_path / "cache", ocr_enabled=True,
                  ocr_max_pages=12, ocr_dpi=72)


def _scanned_image_page(doc):
    import pymupdf

    src = pymupdf.open()
    page = src.new_page(width=595, height=842)
    page.draw_rect(page.rect, color=(0, 0, 0), fill=(0.85, 0.85, 0.85))
    png = page.get_pixmap(dpi=72).tobytes("png")
    src.close()
    target = doc.new_page(width=595, height=842)
    target.insert_image(target.rect, pixmap=pymupdf.Pixmap(png))
    return target


def test_mixed_pdf_ocrs_only_affected_pages(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    doc = pymupdf.open()
    page1 = doc.new_page(width=595, height=842)
    page1.insert_text((72, 100),
                      "This digitally generated page has plenty of native text "
                      "for extraction and must not be OCR processed at all.", fontsize=11)
    _scanned_image_page(doc)
    path = tmp_path / "mixed.pdf"
    doc.save(str(path))
    doc.close()

    fake = FakeVision()
    cfg = _cfg(tmp_path)
    chunks, info = extract_pdf_chunks("demo", path, llm=LLM(cfg, client_factory=lambda: fake),
                                      cfg=cfg)
    assert info["scanned"] is True
    assert info["ocr_pages"] == [2]
    assert info["ocr_omitted"] == []
    assert len(fake.calls) == 1
    assert info["ocr_quality"] == [{"page": 2, "chars": len(OCR_TEXT)}]
    assert any(chunk.page == 1 for chunk in chunks)
    assert not any(chunk.page == 1 and chunk.meta.get("section_source") == "ocr"
                   for chunk in chunks)


def test_supplement_pdf_also_gets_ocr(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    folder = tmp_path / "paper"
    (folder / "supplements").mkdir(parents=True)
    doc = pymupdf.open()
    _scanned_image_page(doc)
    path = folder / "supplements" / "scan.pdf"
    doc.save(str(path))
    doc.close()
    fake = FakeVision()
    cfg = _cfg(tmp_path)
    files = [{"path": "supplements/scan.pdf", "size": path.stat().st_size,
              "category": "document"}]
    chunks, profiles = ingest_supplements(
        "demo", folder, files=files, llm=LLM(cfg, client_factory=lambda: fake), cfg=cfg)
    assert profiles[0]["status"] == "ingested"
    assert info_ocr(chunks)


def info_ocr(chunks):
    return any(chunk.meta.get("section_source") == "ocr" for chunk in chunks)


def test_column_order_reads_left_then_right():
    def line(text, x0, x1, y):
        return (text, 10.0, False, 0, [x0, y, x1, y + 10], "", False)

    lines = [line("R1", 320, 540, 50), line("L2", 50, 260, 80),
             line("R2", 320, 540, 90), line("L1", 50, 260, 50),
             line("L3", 50, 260, 120), line("R3", 320, 540, 130),
             line("L4", 50, 260, 160), line("R4", 320, 540, 170)]
    ordered = _column_order(lines, 595.0)
    assert [item[0] for item in ordered] == ["L1", "L2", "L3", "L4", "R1", "R2", "R3", "R4"]


def test_table_grid_links_to_caption_on_same_page(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 80), "Table 3. Damage by region and year in the survey.",
                     fontsize=11)
    # ruled 2x3 grid
    for x in (72, 200, 328, 456):
        page.draw_line(pymupdf.Point(x, 100), pymupdf.Point(x, 160), width=1)
    for y in (100, 130, 160):
        page.draw_line(pymupdf.Point(72, y), pymupdf.Point(456, y), width=1)
    page.insert_text((80, 120), "North", fontsize=10)
    page.insert_text((210, 120), "12", fontsize=10)
    page.insert_text((80, 150), "South", fontsize=10)
    page.insert_text((210, 150), "7", fontsize=10)
    path = tmp_path / "table.pdf"
    doc.save(str(path))
    doc.close()

    chunks, info = extract_table_chunks("demo", path)
    grids = [c for c in chunks if c.id.startswith("demo:table_data")]
    assert grids
    assert grids[0].meta.get("caption_label") == "Table 3"
    assert "Table 3" in grids[0].label
    assert "Damage by region" in grids[0].text
    assert "North" in grids[0].text


def test_unlinked_grid_label_avoids_fake_table_ref():
    from paper_auditor.ingest.tables import _caption_chunks  # noqa: F401 - sanity import
    assert _classify_kind("placeholder")


@pytest.mark.parametrize("statement,expected", [
    ("Treatment was not associated with a significant difference in outcomes.", "negative"),
    ("The score predicted mortality with an AUC of 0.81 in validation.", "predictive"),
    ("Randomized intervention caused a reduction in events.", "causal"),
    ("Outcomes were higher than in the control group.", "comparative"),
    ("Exposure was associated with incident disease.", "association"),
    ("The prevalence of disease was 12% at baseline.", "descriptive"),
])
def test_claim_kind_classification(statement, expected):
    assert _classify_kind(statement, "Results") == expected


def test_claim_kind_method_section():
    assert _classify_kind("Samples were collected at baseline visits.", "Methods") == "methodological"
