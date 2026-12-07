"""PDF -> paragraph chunks with page, section, bbox and an explicit scanned-PDF flag.

PyMuPDF is the primary reader; pdfplumber is a fallback when it is unavailable.
OCR is never silently invented: a scanned PDF is reported as such.
"""
from __future__ import annotations

import re
from pathlib import Path

from ..schema import Chunk

HEADINGS = {
    "abstract", "summary", "introduction", "background", "results", "result",
    "discussion", "methods", "method", "materials and methods", "experimental",
    "conclusion", "conclusions", "references", "acknowledgements", "acknowledgments",
    "supplementary", "online methods", "statistical analysis", "study design",
    "data availability", "code availability",
}
MAX_PARA_CHARS = 4000


def _clean(text: str) -> str:
    text = re.sub(r"-\n(?=[a-z])", "", text)  # de-hyphenate line wraps
    return re.sub(r"\s+", " ", text).strip()


def _is_heading(line: str) -> bool:
    raw = line.strip()
    if not raw or len(raw) > 90:
        return False
    low = raw.lower().strip(" :§.0123456789")
    if low in HEADINGS:
        return True
    if re.match(r"^\d+(?:\.\d+)*\.?\s+[A-Z][A-Za-z ]{2,70}$", raw):
        return True
    return raw.isupper() and 3 <= len(raw.split()) <= 8


def _section_slug(section: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", section.lower()).strip("-")
    return (slug or "body")[:32]


def _split_large(text: str, limit: int = MAX_PARA_CHARS) -> list[str]:
    if len(text) <= limit:
        return [text]
    parts = re.split(r"(?<=[.!?])\s+", text)
    out, current = [], ""
    for part in parts:
        if current and len(current) + len(part) + 1 > limit:
            out.append(current.strip())
            current = part
        else:
            current = f"{current} {part}".strip()
    if current:
        out.append(current.strip())
    return out


def _paragraphs(text: str) -> list[str]:
    text = _clean(text)
    return [part for part in _split_large(text) if len(part) >= 40]


def _id_for(paper_id: str, page_no: int, section: str, idx: int,
            rel_path: str | None) -> str:
    if rel_path:
        return f"{paper_id}:file:{rel_path}:L{page_no}-{page_no}:c{idx}"
    return f"{paper_id}:p{page_no}:s{_section_slug(section)}:c{idx}"


def _emit(chunks: list[Chunk], paper_id: str, page_no: int, section: str,
          text: str, bbox, kind: str, rel_path: str | None,
          counts: dict[tuple[int, str], int]) -> None:
    for paragraph in _paragraphs(text):
        key = (page_no, _section_slug(section))
        counts[key] = counts.get(key, 0) + 1
        chunks.append(Chunk(
            id=_id_for(paper_id, page_no, section, counts[key], rel_path),
            paper_id=paper_id, kind=kind, text=paragraph, page=page_no,
            section=section, bbox=bbox,
            label=f"p. {page_no} / {section}",
            file=rel_path or "paper.pdf",
        ))


def extract_pdf_chunks(paper_id: str, pdf_path: str | Path, kind: str = "text",
                       rel_path: str | None = None,
                       max_pages: int | None = None) -> tuple[list[Chunk], dict]:
    """Read a PDF. Returns chunks plus diagnostics; never raises on a bad file."""
    path = Path(pdf_path)
    info = {"path": str(path), "pages": 0, "scanned": False, "title": "", "error": None,
            "reader": None, "chars": 0}
    try:
        import pymupdf as fitz  # PyMuPDF >= 2.0
    except ImportError:
        try:
            import fitz  # older PyMuPDF
        except ImportError:
            fitz = None
    if fitz is not None:
        return _extract_fitz(paper_id, path, kind, rel_path, max_pages, info, fitz)
    return _extract_pdfplumber(paper_id, path, kind, rel_path, max_pages, info)


def _extract_fitz(paper_id, path, kind, rel_path, max_pages, info, fitz) -> tuple[list[Chunk], dict]:
    chunks: list[Chunk] = []
    info["reader"] = "pymupdf"
    try:
        with fitz.open(str(path)) as doc:
            info["pages"] = doc.page_count
            meta_title = (doc.metadata or {}).get("title", "") or ""
            if meta_title.strip() and meta_title.strip().lower() not in {"untitled", "none"}:
                info["title"] = meta_title.strip()
            section = "Front matter"
            counts: dict[tuple[int, str], int] = {}
            for page_no, page in enumerate(doc, start=1):
                if max_pages and page_no > max_pages:
                    break
                try:
                    blocks = page.get_text("blocks")
                except Exception:
                    blocks = []
                for block in blocks:
                    if len(block) < 7 or block[6] != 0:
                        continue  # image block
                    bbox = [round(float(v), 1) for v in block[:4]]
                    text = str(block[4])
                    if not text.strip():
                        continue
                    info["chars"] += len(text)
                    lines = [line for line in text.splitlines() if line.strip()]
                    if lines and _is_heading(lines[0]):
                        section = lines[0].strip(" :")
                        if len(lines) <= 2:
                            continue
                        text = "\n".join(lines[1:])  # heading and body shared one block
                    if not info["title"] and page_no == 1:
                        info["title"] = lines[0].strip() if lines else ""
                    _emit(chunks, paper_id, page_no, section, text, bbox, kind, rel_path,
                          counts)
            if info["pages"] and info["chars"] < 50 * info["pages"]:
                info["scanned"] = True
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return chunks, info


def _extract_pdfplumber(paper_id, path, kind, rel_path, max_pages, info) -> tuple[list[Chunk], dict]:
    chunks: list[Chunk] = []
    info["reader"] = "pdfplumber"
    try:
        import pdfplumber
    except ImportError:
        info["error"] = "neither PyMuPDF nor pdfplumber is installed"
        return chunks, info
    try:
        with pdfplumber.open(str(path)) as pdf:
            info["pages"] = len(pdf.pages)
            section = "Front matter"
            counts: dict[tuple[int, str], int] = {}
            for page_no, page in enumerate(pdf.pages, start=1):
                if max_pages and page_no > max_pages:
                    break
                text = page.extract_text() or ""
                info["chars"] += len(text)
                if not info["title"] and text.strip():
                    info["title"] = text.splitlines()[0].strip()
                current: list[str] = []
                for line in text.splitlines():
                    if _is_heading(line):
                        if current:
                            _emit(chunks, paper_id, page_no, section, "\n".join(current),
                                  list(page.bbox), kind, rel_path, counts)
                            current = []
                        section = line.strip(" :")
                    else:
                        current.append(line)
                if current:
                    _emit(chunks, paper_id, page_no, section, "\n".join(current),
                          list(page.bbox), kind, rel_path, counts)
            if info["pages"] and info["chars"] < 50 * info["pages"]:
                info["scanned"] = True
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return chunks, info
