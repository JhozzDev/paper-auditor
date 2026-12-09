"""Vision OCR uses the active provider, disk cache and normal chunk IDs."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from paper_auditor.config import Config
from paper_auditor.ingest.pdf import extract_pdf_chunks
from paper_auditor.llm import LLM

OCR_TEXT = ("Abstract\nThe score was associated with diabetes (HR 1.12, p = 0.01).\n\n"
            "Results\nThe C statistic was 0.581 (p = 0.01).")


class FakeVision:
    def __init__(self):
        self.calls = []

    async def ocr(self, *, model, png_bytes, prompt, timeout_s):
        self.calls.append((model, len(png_bytes), prompt))
        usage = SimpleNamespace(prompt_token_count=100, candidates_token_count=50,
                                cached_content_token_count=0)
        return OCR_TEXT, SimpleNamespace(usage_metadata=usage)


def _cfg(tmp_path, **changes):
    values = dict(api_key="key", model_fast="fast", model_strong="strong",
                  cache_dir=tmp_path / "cache", ocr_enabled=True,
                  ocr_max_pages=1, ocr_dpi=72)
    values.update(changes)
    return Config(**values)


def test_ocr_cache_and_telemetry(tmp_path):
    fake = FakeVision()
    client = LLM(_cfg(tmp_path), client_factory=lambda: fake)
    first, reason = asyncio.run(client.ocr_page(b"png-bytes", 1))
    second, reason2 = asyncio.run(client.ocr_page(b"png-bytes", 1))
    assert reason == reason2 == ""
    assert first == second == OCR_TEXT
    assert len(fake.calls) == 1
    assert client.telemetry[0].role == "ocr"
    assert client.telemetry[0].cache_hit is False
    assert client.telemetry[1].cache_hit is True


def test_scanned_pdf_ocr_emits_normal_chunks(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    source = pymupdf.open()
    page = source.new_page(width=595, height=842)
    page.draw_rect(pymupdf.Rect(20, 20, 575, 822), color=(0, 0, 0), fill=(0.85, 0.85, 0.85))
    png = page.get_pixmap(dpi=72).tobytes("png")
    doc = pymupdf.open()
    doc.new_page(width=595, height=842).insert_image(
        pymupdf.Rect(20, 20, 575, 822), pixmap=pymupdf.Pixmap(png))
    path = tmp_path / "scanned.pdf"
    doc.save(str(path))
    doc.close()
    source.close()

    fake = FakeVision()
    chunks, info = extract_pdf_chunks("demo", path, llm=LLM(_cfg(tmp_path),
                                                            client_factory=lambda: fake),
                                      cfg=_cfg(tmp_path))
    assert info["scanned"] is True
    assert info["ocr_applied"] is True
    assert info["ocr_pages"] == [1]
    assert info["ocr_omitted"] == []
    assert len(fake.calls) == 1
    ocr_chunks = [chunk for chunk in chunks if chunk.meta.get("section_source") == "ocr"]
    assert ocr_chunks
    assert all(chunk.id.startswith("demo:p1:s") for chunk in ocr_chunks)
