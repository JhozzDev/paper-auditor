"""Data and supplements -> chunks, with per-file and per-sheet pandas profiles.

The inventory decides what exists; this module never assumes a fixed folder.
Every file it is given ends with a status, so an unsupported binary (an R
`.rda`, a 24 MB workbook) is reported as not parsed instead of being counted as
absent data.
"""
from __future__ import annotations

import html
import json
import re
import zipfile
from pathlib import Path

from ..schema import Chunk
from .pdf import _clean, _split_large, extract_pdf_chunks

TABULAR = {".csv", ".tsv", ".xlsx", ".xls"}
TEXTUAL = {".txt", ".md", ".rd"}
BINARY = {".dta", ".sav", ".npy", ".h5", ".hdf5",
          ".zip", ".gz", ".bz2", ".xz", ".tar", ".bam", ".fastq", ".png", ".jpg",
          ".jpeg", ".tif", ".tiff", ".svg", ".eps", ".doc", ".ppt", ".pptx"}
MAX_ROWS_INLINE = 500
MAX_XLSX_BYTES = 20 * 1024 * 1024
MAX_TEXT_BYTES = 5 * 1024 * 1024


def _safe(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_") or "sheet"


def _profile_text(df, sheet: str) -> str:
    columns = ", ".join(f"{name} ({dtype})" for name, dtype in df.dtypes.items()) or "none"
    return (f"[{sheet}] {len(df)} rows x {len(df.columns)} columns. Columns: {columns}. "
            f"Missing cells: {int(df.isna().sum().sum())}.")


def _preview(df, limit: int = MAX_ROWS_INLINE) -> str:
    try:
        return df.head(limit).to_csv(index=False, sep="|").strip()
    except Exception:
        return df.head(limit).to_string()


def _frames_to_chunks(paper_id: str, rel: str, frames: dict) -> tuple[list[Chunk], list[dict]]:
    """Shared frame -> sheet chunks + rich profile (columns, dtypes, missing)."""
    chunks: list[Chunk] = []
    sheet_info = []
    for sheet, df in frames.items():
        missing_by_column = {str(col): int(count) for col, count in df.isna().sum().items()
                             if int(count) > 0}
        sheet_info.append({
            "name": sheet, "rows": len(df), "columns": len(df.columns),
            "column_names": [str(col) for col in df.columns],
            "dtypes": {str(col): str(dtype) for col, dtype in df.dtypes.items()},
            "missing": int(df.isna().sum().sum()),
            "missing_by_column": missing_by_column})
        base = f"{paper_id}:sheet:{rel}:{_safe(sheet)}"
        if df.empty:
            chunks.append(Chunk(id=f"{base}:empty", paper_id=paper_id, kind="sheet",
                                text=_profile_text(df, sheet), file=rel,
                                label=f"{rel} [{sheet}] empty"))
            continue
        for start in range(0, min(len(df), MAX_ROWS_INLINE), 100):
            end = min(start + 100, len(df))
            chunks.append(Chunk(
                id=f"{base}!A{start + 2}:Z{end + 1}", paper_id=paper_id, kind="sheet",
                text=f"{_profile_text(df, sheet)}\n{_preview(df.iloc[start:end])}"[:12000],
                file=rel, label=f"{rel} [{sheet}] rows {start + 1}-{end}",
                meta={"sheet": sheet, "row_start": start + 1, "row_end": end,
                      "rows": len(df), "columns": [str(c) for c in df.columns[:80]]}))
        chunks.append(Chunk(
            id=f"{paper_id}:file:{rel}:profile:{_safe(sheet)}", paper_id=paper_id,
            kind="sheet", text=_profile_text(df, sheet), file=rel,
            label=f"Profile of {rel} [{sheet}]",
            meta={"profile": True, "sheet": sheet, "rows": len(df)}))
    return chunks, sheet_info


def _xlsx_sheet_names(path: Path) -> list[str]:
    try:
        with zipfile.ZipFile(path) as archive:
            xml = archive.read("xl/workbook.xml").decode("utf-8", "replace")
        return [html.unescape(name) for name in re.findall(r'<sheet[^>]*name="([^"]+)"', xml)]
    except Exception:
        return []


def _tabular(paper_id: str, path: Path, rel: str, size: int
             ) -> tuple[list[Chunk], dict]:
    import pandas as pd

    chunks: list[Chunk] = []
    profile = {"path": rel, "kind": path.suffix.lower().lstrip("."), "status": "ingested",
               "rows": 0, "sheets": [], "error": None}
    if path.suffix.lower() in {".xlsx", ".xls"} and size > MAX_XLSX_BYTES:
        names = _xlsx_sheet_names(path)
        profile.update(status="profiled", rows=None,
                       reason=f"{size // 1024 // 1024} MB workbook: sheet inventory only")
        profile["sheets"] = [{"name": name, "rows": None, "columns": None} for name in names]
        if names:
            chunks.append(Chunk(
                id=f"{paper_id}:file:{rel}:sheets", paper_id=paper_id, kind="sheet",
                file=rel, label=f"Sheets of {rel}",
                text=f"Workbook {rel}: {len(names)} sheets: {', '.join(names)}. "
                     "Rows and columns were not parsed because the file exceeds the "
                     f"{MAX_XLSX_BYTES // 1024 // 1024} MB Phase-1 limit.",
                meta={"sheets": names, "profile_only": True}))
        return chunks, profile
    try:
        if path.suffix.lower() in {".xlsx", ".xls"}:
            frames = pd.read_excel(path, sheet_name=None)
        else:
            sep = "\t" if path.suffix.lower() == ".tsv" else ","
            try:
                frame = pd.read_csv(path, sep=sep, low_memory=False, encoding="utf-8-sig")
            except UnicodeDecodeError:
                frame = pd.read_csv(path, sep=sep, low_memory=False, encoding="latin-1")
            frames = {path.stem: frame}
    except ImportError as exc:
        profile.update(status="unreadable",
                       reason=f"missing optional dependency for {path.suffix.lower()} "
                              f"files (e.g. xlrd for .xls): {exc}")
        return chunks, profile
    except Exception as exc:
        profile.update(status="unreadable", error=f"{type(exc).__name__}: {exc}")
        return chunks, profile

    frame_chunks, sheet_info = _frames_to_chunks(paper_id, rel, frames)
    chunks.extend(frame_chunks)
    profile["sheets"] = sheet_info
    profile["rows"] = sum(info["rows"] for info in sheet_info)
    return chunks, profile


def _parquet(paper_id: str, path: Path, rel: str) -> tuple[list[Chunk], dict]:
    """Parquet via pandas' engine (pyarrow/fastparquet); explicit if unavailable."""
    import pandas as pd

    profile = {"path": rel, "kind": "parquet", "status": "ingested",
               "rows": 0, "sheets": [], "error": None}
    try:
        frame = pd.read_parquet(path)
    except ImportError:
        return [], {**profile, "status": "unreadable",
                    "reason": "Parquet requires pyarrow or fastparquet, which are not installed; "
                              "the file was not parsed"}
    except Exception as exc:
        return [], {**profile, "status": "unreadable",
                    "error": f"{type(exc).__name__}: {exc}"}
    chunks, sheet_info = _frames_to_chunks(paper_id, rel, {path.stem: frame})
    profile["sheets"] = sheet_info
    profile["rows"] = sum(info["rows"] for info in sheet_info)
    return chunks, profile


def _json_data(paper_id: str, path: Path, rel: str) -> tuple[list[Chunk], dict]:
    """JSON: list-of-objects becomes a table; objects/scalars become text chunks."""
    profile = {"path": rel, "kind": "json", "status": "ingested", "rows": 0,
               "sheets": [], "error": None}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        return [], {**profile, "status": "unreadable",
                    "error": f"{type(exc).__name__}: {exc}"}
    if isinstance(data, list) and all(isinstance(item, dict) for item in data):
        import pandas as pd

        frame = pd.DataFrame(data)
        chunks, sheet_info = _frames_to_chunks(paper_id, rel, {path.stem or "records": frame})
        profile["sheets"] = sheet_info
        profile["rows"] = sum(info["rows"] for info in sheet_info)
        profile["structure"] = "records"
        return chunks, profile
    lines = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True).splitlines() or [""]
    chunks = []
    for start in range(0, len(lines), 120):
        block = lines[start:start + 120]
        chunks.append(Chunk(
            id=f"{paper_id}:file:{rel}:L{start + 1}-{start + len(block)}",
            paper_id=paper_id, kind="supplement", text="\n".join(block)[:12000],
            file=rel, line_start=start + 1, line_end=start + len(block),
            label=f"{rel}:L{start + 1}-{start + len(block)}"))
    profile.update(structure="object" if isinstance(data, dict) else type(data).__name__,
                   keys=list(data)[:80] if isinstance(data, dict) else [],
                   lines=len(lines), chars=sum(len(line) for line in lines))
    return chunks, profile


def _rdata(paper_id: str, path: Path, rel: str) -> tuple[list[Chunk], dict]:
    """R data (.rda/.rds) via optional pyreadr; explicit limitation when absent."""
    ext = path.suffix.lower().lstrip(".")
    profile = {"path": rel, "kind": ext, "status": "unreadable", "rows": 0,
               "sheets": [], "error": None}
    try:
        import pyreadr
    except ImportError:
        return [], {**profile,
                    "reason": "R data file not parsed: pyreadr is not installed "
                              "(optional dependency)"}
    try:
        result = pyreadr.read_file(str(path))
        frames = {}
        for name, obj in result.items():
            frame = obj.to_dataframe() if hasattr(obj, "to_dataframe") else None
            if frame is not None and hasattr(frame, "columns"):
                frames[str(name)] = frame
    except Exception as exc:
        return [], {**profile, "error": f"{type(exc).__name__}: {exc}"}
    if not frames:
        return [], {**profile, "reason": "R data file parsed but no tabular object was found"}
    chunks, sheet_info = _frames_to_chunks(paper_id, rel, frames)
    profile.update(status="ingested", sheets=sheet_info,
                   rows=sum(info["rows"] for info in sheet_info))
    return chunks, profile


def _docx_text(path: Path) -> str:
    try:
        with zipfile.ZipFile(path) as archive:
            xml = archive.read("word/document.xml").decode("utf-8", "replace")
        xml = re.sub(r"</w:p>", "\n\n", xml)
        return html.unescape(re.sub(r"<[^>]+>", "", xml))
    except Exception:
        return ""


def _text_chunks(paper_id: str, path: Path, rel: str) -> tuple[list[Chunk], dict]:
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines() or [""]
    chunks = []
    for start in range(0, len(lines), 120):
        block = lines[start:start + 120]
        chunks.append(Chunk(
            id=f"{paper_id}:file:{rel}:L{start + 1}-{start + len(block)}",
            paper_id=paper_id, kind="supplement", text="\n".join(block)[:12000],
            file=rel, line_start=start + 1, line_end=start + len(block),
            label=f"{rel}:L{start + 1}-{start + len(block)}"))
    return chunks, {"path": rel, "kind": path.suffix.lower() or "text",
                    "status": "ingested", "chars": len(text), "lines": len(lines),
                    "error": None}


def _one_file(paper_id: str, folder: Path, rel: str, size: int,
              llm=None, cfg=None) -> tuple[list[Chunk], dict]:
    path = folder / rel
    ext = path.suffix.lower()
    if ext in TABULAR:
        return _tabular(paper_id, path, rel, size)
    if ext == ".pdf":
        chunks, info = extract_pdf_chunks(paper_id, path, kind="supplement",
                                          rel_path=rel, max_pages=80, llm=llm, cfg=cfg)
        return chunks, {"path": rel, "kind": "pdf", "status": "ingested",
                        "pages": info.get("pages"), "scanned": info.get("scanned"),
                        "error": info.get("error")}
    if ext == ".docx":
        text = _clean(_docx_text(path))
        chunks = [Chunk(id=f"{paper_id}:file:{rel}:part{idx}", paper_id=paper_id,
                        kind="supplement", text=part, file=rel,
                        label=f"{rel} part {idx}")
                  for idx, part in enumerate(_split_large(text), start=1)]
        return chunks, {"path": rel, "kind": "docx", "status": "ingested",
                        "chars": len(text), "error": None}
    if ext in TEXTUAL or (not ext and size <= MAX_TEXT_BYTES):
        return _text_chunks(paper_id, path, rel)
    if ext == ".parquet":
        return _parquet(paper_id, path, rel)
    if ext == ".json":
        return _json_data(paper_id, path, rel)
    if ext in {".rda", ".rds"}:
        return _rdata(paper_id, path, rel)
    if ext in BINARY:
        reason = ("R data file" if ext in {".rda", ".rds"} else
                  "binary/statistical data")
        return [], {"path": rel, "kind": ext.lstrip("."), "status": "unreadable",
                    "reason": f"{reason} not parsed in Phase 1", "error": None}
    return [], {"path": rel, "kind": ext.lstrip(".") or "unknown", "status": "unreadable",
                "reason": f"unsupported extension {ext or '(none)'}", "error": None}


def _candidate_files(folder: Path) -> list[tuple[str, int]]:
    found = []
    for sub in ("data", "supplements"):
        root = folder / sub
        if root.is_dir():
            found.extend((path.relative_to(folder).as_posix(), path.stat().st_size)
                         for path in sorted(p for p in root.rglob("*") if p.is_file()))
    return found


def ingest_supplements(paper_id: str, folder: Path,
                       files: list[dict] | None = None, llm=None, cfg=None
                       ) -> tuple[list[Chunk], list[dict]]:
    """Inventory-driven. A failure is recorded per file, never fatal."""
    folder = Path(folder)
    if files is None:
        entries = _candidate_files(folder)
    else:
        entries = []
        for entry in files:
            rel = str(entry.get("path", ""))
            parts = rel.split("/")
            if not rel or rel == "paper.pdf" or parts[0] == "outputs":
                continue
            if entry.get("category") == "data" or parts[0] in {"data", "supplements"}:
                entries.append((rel, int(entry.get("size", 0))))
    chunks: list[Chunk] = []
    profiles: list[dict] = []
    for rel, size in entries:
        try:
            new_chunks, profile = _one_file(paper_id, folder, rel, size, llm=llm, cfg=cfg)
        except Exception as exc:
            new_chunks, profile = [], {"path": rel, "status": "unreadable",
                                       "error": f"{type(exc).__name__}: {exc}"}
        chunks.extend(new_chunks)
        profiles.append(profile)
    return chunks, profiles
