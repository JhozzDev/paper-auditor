"""Table and figure captions -> first-class citable chunks with stable IDs.

Captions come from fast PyMuPDF text when available; pdfplumber (slow object
parsing) only extracts grids on pages that mention a table caption (plus the
following page, for split tables). Without PyMuPDF the previous behaviour is
kept as fallback.
"""
from __future__ import annotations

import re
from pathlib import Path

from ..schema import Chunk

CAPTION_RE = re.compile(
    r"\b(Table|Fig(?:ure)?\.?)\s*([0-9]{1,2}[A-Z]?)\b[.:]?\s*(.{0,400})", re.IGNORECASE)
TABLE_REF_RE = re.compile(r"\bTable\s*\d", re.IGNORECASE)
TABLE_CAPTION_RE = re.compile(r"(?m)^\s*Table\s*\d+\s*[.:]", re.IGNORECASE)
MAX_TABLES = 25


def _caption_chunks(paper_id: str, text: str, page: int, section: str | None) -> list[Chunk]:
    chunks: list[Chunk] = []
    for match in CAPTION_RE.finditer(text):
        is_table = match.group(1).lower().startswith("table")
        kind = "table" if is_table else "figure"
        number = match.group(2).upper()
        label = f"{'Table' if is_table else 'Figure'} {number}"
        cid = f"{paper_id}:{'table' if is_table else 'fig'}{number}"
        caption = re.sub(r"\s+", " ", match.group(0)).strip()
        chunks.append(Chunk(id=cid, paper_id=paper_id, kind=kind, text=caption[:1500],
                            page=page, section=section, label=label,
                            file="paper.pdf", meta={"number": number}))
    return chunks


def _fitz_texts(pdf_path: Path) -> list[str] | None:
    try:
        import pymupdf
    except ImportError:
        return None
    try:
        with pymupdf.open(str(pdf_path)) as doc:
            return [page.get_text() or "" for page in doc]
    except Exception:
        return None


def extract_table_chunks(paper_id: str, pdf_path: str | Path) -> tuple[list[Chunk], dict]:
    """Pair pdfplumber tables with captions; captions alone still become figure chunks."""
    info = {"tables": 0, "figures": 0, "captions": 0, "error": None}
    found: dict[str, Chunk] = {}
    texts = _fitz_texts(Path(pdf_path))
    captions_by_page: dict[int, list[Chunk]] = {}
    if texts is not None:
        for page_no, page_text in enumerate(texts, start=1):
            if page_no > 60:
                break
            captions = _caption_chunks(paper_id, re.sub(r"\s+", " ", page_text), page_no, None)
            captions_by_page[page_no] = captions
            for chunk in captions:
                found.setdefault(chunk.id, chunk)
        caption_pages = {page_no for page_no, page_text in enumerate(texts, start=1)
                         if TABLE_CAPTION_RE.search(page_text)}
        if caption_pages:
            candidate_pages = caption_pages | {p + 1 for p in caption_pages}
        else:  # unusual layout: fall back to pages merely referencing a table
            candidate_pages = {page_no for page_no, page_text in enumerate(texts, start=1)
                               if TABLE_REF_RE.search(page_text)}
            candidate_pages |= {page_no + 1 for page_no in list(candidate_pages)}
    else:
        candidate_pages = None  # fallback: every page, previous behaviour
    try:
        import pdfplumber
        with pdfplumber.open(str(pdf_path)) as pdf:
            table_no = 0
            for page_no, page in enumerate(pdf.pages, start=1):
                if page_no > 60 or table_no >= MAX_TABLES:
                    break
                if candidate_pages is not None and page_no not in candidate_pages:
                    continue
                if texts is None:
                    try:
                        page_text = page.extract_text() or ""
                    except Exception:
                        page_text = ""
                    captions = _caption_chunks(
                        paper_id, re.sub(r"\s+", " ", page_text), page_no, None)
                    captions_by_page[page_no] = captions
                    for chunk in captions:
                        found.setdefault(chunk.id, chunk)
                table_captions = [c for c in captions_by_page.get(page_no, [])
                                  if c.kind == "table"]
                try:
                    tables = page.extract_tables()
                except Exception:
                    tables = []
                for position, table in enumerate(tables):
                    if not table or len(table) < 2 or table_no >= MAX_TABLES:
                        continue
                    table_no += 1
                    cid = f"{paper_id}:table_data{table_no}"
                    rows = [" | ".join((cell or "").replace("\n", " ").strip()
                                       for cell in row) for row in table[:80]]
                    caption = table_captions[position] if position < len(table_captions) else None
                    meta = {"rows": len(table), "table_no": table_no}
                    if caption is not None:
                        meta.update(caption_chunk_id=caption.id,
                                    caption_label=caption.label,
                                    caption_text=caption.text[:400])
                        label = f"{caption.label} (extracted grid)"
                    else:
                        label = f"Extracted table grid {table_no} (no caption linked)"
                    # The caption is prepended so quotes from the grid chunk stay verbatim.
                    text = (f"{caption.text}\n" if caption is not None else "") + "\n".join(rows)
                    found[cid] = Chunk(id=cid, paper_id=paper_id, kind="table",
                                       text=text, page=page_no,
                                       label=label, file="paper.pdf", meta=meta)
                    info["tables"] += 1
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    info["captions"] = len(found)
    info["figures"] = sum(1 for c in found.values() if c.kind == "figure")
    return list(found.values()), info
