"""Data and supplements -> chunks, with pandas profiles for tabular files."""
from __future__ import annotations

import html
import re
import zipfile
from pathlib import Path

from ..schema import Chunk
from .pdf import extract_pdf_chunks, _clean, _split_large

TABULAR = {".csv", ".tsv", ".xlsx", ".xls"}
TEXTUAL = {".txt", ".md", ".json"}  # source code is handled by ingest/code.py
MAX_ROWS_INLINE = 200


def _profile(df, name: str) -> str:
    cols = ", ".join(f"{c} ({df[c].dtype})" for c in df.columns[:40])
    return (f"[{name}] {len(df)} rows x {len(df.columns)} columns. Columns: {cols}. "
            f"Missing cells: {int(df.isna().sum().sum())}.")


def _frame_rows(df, limit: int = MAX_ROWS_INLINE) -> str:
    try:
        return df.head(limit).to_csv(index=False, sep="|").strip()
    except Exception:
        return df.head(limit).to_string()


def _tabular_chunks(paper_id: str, path: Path, rel: str) -> tuple[list[Chunk], dict]:
    import pandas as pd

    chunks: list[Chunk] = []
    profile = {"path": rel, "rows": 0, "columns": 0, "error": None}
    try:
        if path.suffix.lower() in {".xlsx", ".xls"}:
            sheets = pd.read_excel(path, sheet_name=None)
        else:
            sep = "\t" if path.suffix.lower() == ".tsv" else ","
            try:
                frame = pd.read_csv(path, sep=sep, low_memory=False)
            except UnicodeDecodeError:
                frame = pd.read_csv(path, sep=sep, low_memory=False, encoding="latin-1")
            sheets = {path.stem: frame}
        for sheet, df in sheets.items():
            profile["rows"] += len(df)
            profile["columns"] = max(profile["columns"], len(df.columns))
            step = 100
            for start in range(0, max(1, len(df)), step):
                if start >= 500:
                    break  # inline preview is bounded; the profile reports the true size
                end = min(start + step, len(df))
                cid = f"{paper_id}:sheet:{rel}:{sheet}!A{start + 2}:Z{end + 1}"
                text = f"{_profile(df, sheet)}\n{_frame_rows(df.iloc[start:end])}"
                chunks.append(Chunk(id=cid, paper_id=paper_id, kind="sheet",
                                    text=text[:12000], file=rel,
                                    label=f"{rel} [{sheet}] rows {start + 1}-{end}",
                                    meta={"sheet": sheet, "row_start": start + 1,
                                          "row_end": end, "rows": len(df),
                                          "columns": list(map(str, df.columns[:80]))}))
            if not df.empty:
                chunks.append(Chunk(id=f"{paper_id}:file:{rel}:profile", paper_id=paper_id,
                                    kind="sheet", text=_profile(df, sheet), file=rel,
                                    label=f"Profile of {rel} [{sheet}]",
                                    meta={"profile": True, "sheet": sheet}))
    except Exception as exc:
        profile["error"] = f"{type(exc).__name__}: {exc}"
    return chunks, profile


def _docx_text(path: Path) -> str:
    try:
        with zipfile.ZipFile(path) as zf:
            xml = zf.read("word/document.xml").decode("utf-8", errors="replace")
        xml = re.sub(r"</w:p>", "\n\n", xml)
        return html.unescape(re.sub(r"<[^>]+>", "", xml))
    except Exception:
        return ""


def ingest_supplements(paper_id: str, folder: Path) -> tuple[list[Chunk], list[dict]]:
    """Walk data/ and supplements/. A failure is recorded per file, never fatal."""
    chunks: list[Chunk] = []
    profiles: list[dict] = []
    for sub in ("data", "supplements"):
        root = folder / sub
        if not root.is_dir():
            continue
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            rel = path.relative_to(folder).as_posix()
            ext = path.suffix.lower()
            if ext in TABULAR:
                new_chunks, profile = _tabular_chunks(paper_id, path, rel)
                chunks.extend(new_chunks)
                profiles.append(profile)
            elif ext == ".pdf":
                new_chunks, info = extract_pdf_chunks(paper_id, path, kind="supplement",
                                                      rel_path=rel, max_pages=80)
                chunks.extend(new_chunks)
                profiles.append({"path": rel, "pdf_pages": info.get("pages"),
                                 "scanned": info.get("scanned"), "error": info.get("error")})
            elif ext == ".docx":
                text = _clean(_docx_text(path))
                for idx, part in enumerate(_split_large(text), start=1):
                    chunks.append(Chunk(id=f"{paper_id}:file:{rel}:part{idx}", paper_id=paper_id,
                                        kind="supplement", text=part, file=rel,
                                        label=f"{rel} part {idx}"))
                profiles.append({"path": rel, "chars": len(text)})
            elif ext in TEXTUAL:
                text = path.read_text(encoding="utf-8", errors="replace")
                lines = text.splitlines()
                for idx in range(0, len(lines), 120):
                    block = lines[idx:idx + 120]
                    chunks.append(Chunk(
                        id=f"{paper_id}:file:{rel}:L{idx + 1}-{idx + len(block)}",
                        paper_id=paper_id, kind="supplement", text="\n".join(block)[:12000],
                        file=rel, line_start=idx + 1, line_end=idx + len(block),
                        label=f"{rel}:L{idx + 1}-{idx + len(block)}"))
                profiles.append({"path": rel, "chars": len(text)})
    return chunks, profiles
