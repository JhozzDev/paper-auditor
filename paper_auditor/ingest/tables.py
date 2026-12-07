"""Table and figure captions -> first-class citable chunks with stable IDs."""
from __future__ import annotations

import re
from pathlib import Path

from ..schema import Chunk

CAPTION_RE = re.compile(
    r"\b(Table|Fig(?:ure)?\.?)\s*([0-9]{1,2}[A-Z]?)\b[.:]?\s*(.{0,240})", re.IGNORECASE)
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


def extract_table_chunks(paper_id: str, pdf_path: str | Path) -> tuple[list[Chunk], dict]:
    """Pair pdfplumber tables with captions; captions alone still become figure chunks."""
    info = {"tables": 0, "figures": 0, "captions": 0, "error": None}
    found: dict[str, Chunk] = {}
    try:
        import pdfplumber
        with pdfplumber.open(str(pdf_path)) as pdf:
            table_no = 0
            for page_no, page in enumerate(pdf.pages, start=1):
                if page_no > 60 or table_no >= MAX_TABLES:
                    break
                try:
                    page_text = page.extract_text() or ""
                except Exception:
                    page_text = ""
                for chunk in _caption_chunks(paper_id, page_text, page_no, None):
                    found.setdefault(chunk.id, chunk)
                try:
                    tables = page.extract_tables()
                except Exception:
                    tables = []
                for table in tables:
                    if not table or len(table) < 2 or table_no >= MAX_TABLES:
                        continue
                    table_no += 1
                    cid = f"{paper_id}:table_data{table_no}"
                    rows = [" | ".join((cell or "").replace("\n", " ").strip()
                                       for cell in row) for row in table[:80]]
                    found[cid] = Chunk(id=cid, paper_id=paper_id, kind="table",
                                       text="\n".join(rows), page=page_no,
                                       label=f"Extracted table {table_no}", file="paper.pdf",
                                       meta={"rows": len(table), "table_no": table_no})
                    info["tables"] += 1
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    info["captions"] = len(found)
    info["figures"] = sum(1 for c in found.values() if c.kind == "figure")
    return list(found.values()), info
