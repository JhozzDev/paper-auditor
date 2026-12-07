"""Folder inventory with stable IDs and explicit missing-material reporting."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

CODE_EXT = {".py", ".r", ".rmd", ".ipynb", ".sh", ".bash", ".ps1", ".jl", ".m"}
DATA_EXT = {".csv", ".tsv", ".xlsx", ".xls", ".json", ".parquet", ".dta", ".sav",
            ".rda", ".rds", ".txt"}
DOC_EXT = {".pdf", ".docx", ".md", ".txt", ".rtf"}


def slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", value).strip("-").lower()
    return slug or "paper"


def stable_paper_id(folder: Path) -> str:
    """Folder basename is the stable ID; a short path hash disambiguates generic names."""
    base = slugify(folder.resolve().name)
    if base in {"paper", "papers", "data", "supplement", "supplements"}:
        digest = hashlib.sha1(str(folder.resolve()).encode("utf-8")).hexdigest()[:6]
        return f"{base}-{digest}"
    return base


@dataclass
class Inventory:
    paper_id: str
    folder: Path
    files: list[dict] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    has_pdf: bool = False
    has_data: bool = False
    has_supplements: bool = False
    has_code: bool = False

    def to_dict(self) -> dict:
        return {
            "paper_id": self.paper_id,
            "folder": str(self.folder),
            "has_pdf": self.has_pdf,
            "has_data": self.has_data,
            "has_supplements": self.has_supplements,
            "has_code": self.has_code,
            "missing": self.missing,
            "files": self.files,
        }


def inventory(folder: str | Path) -> Inventory:
    folder = Path(folder).resolve()
    inv = Inventory(paper_id=stable_paper_id(folder), folder=folder)
    if not folder.exists():
        inv.missing.append("paper folder does not exist")
        return inv
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        rel = path.relative_to(folder)
        if any(part.startswith(".") for part in rel.parts):
            continue
        if rel.parts and rel.parts[0] == "outputs":
            continue
        ext = path.suffix.lower()
        if ext in CODE_EXT:
            category = "code"
        elif ext in DATA_EXT:
            category = "data"
        elif ext in DOC_EXT:
            category = "document"
        else:
            category = "other"
        inv.files.append({"path": rel.as_posix(), "size": path.stat().st_size,
                          "ext": ext, "category": category})
    inv.has_pdf = (folder / "paper.pdf").is_file() or any(
        f["path"].lower().endswith(".pdf") and "/" not in f["path"] for f in inv.files)
    inv.has_data = any(f["category"] == "data" for f in inv.files)
    inv.has_supplements = any("supplement" in part.lower()
                              for f in inv.files for part in f["path"].split("/"))
    inv.has_code = any(f["category"] == "code" for f in inv.files)
    if not (folder / "paper.pdf").is_file():
        inv.missing.append("paper.pdf at folder root")
    if not (folder / "README.md").is_file():
        inv.missing.append("README.md describing the folder")
    if not inv.has_data:
        inv.missing.append("data files (none found anywhere in the folder)")
    if not inv.has_supplements:
        inv.missing.append("supplements/")
    if not inv.has_code:
        inv.missing.append("analysis code")
    return inv


def main_pdf(folder: Path) -> Path | None:
    """Prefer paper.pdf, then the first PDF outside supplements/data."""
    root = folder / "paper.pdf"
    if root.is_file():
        return root
    for path in sorted(folder.glob("*.pdf")):
        return path
    for path in sorted(folder.rglob("*.pdf")):
        if not any(part in {"supplements", "data"} for part in
                   path.relative_to(folder).parts[:-1]):
            return path
    return None


def text_chunks_from_folder(paper_id: str, folder: Path) -> list:
    """Fallback evidence when no PDF is readable: README and root text files."""
    from ..schema import Chunk

    chunks: list[Chunk] = []
    for name in ("README.md", "readme.md", "README.txt"):
        path = folder / name
        if path.is_file():
            text = path.read_text(encoding="utf-8", errors="replace")
            chunks.append(Chunk(
                id=f"{paper_id}:readme:L1-{max(1, text.count(chr(10)) + 1)}",
                paper_id=paper_id, kind="readme", text=text[:12000], section="README",
                label=name, file=name, line_start=1,
                line_end=max(1, text.count("\n") + 1)))
            break
    return chunks
