"""Code files -> file:line chunks. Nothing is executed in Phase 1."""
from __future__ import annotations

import json
from pathlib import Path

from ..schema import Chunk

CODE_EXT = {".py", ".r", ".rmd", ".sh", ".bash", ".ps1", ".jl", ".m", ".ipynb"}
WINDOW = 60


def _notebook_text(path: Path) -> str:
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        lines = []
        for cell in data.get("cells", []):
            lines.append(f"# --- cell {cell.get('cell_type', 'code')} ---")
            lines.extend("".join(cell.get("source", [])).splitlines())
        return "\n".join(lines)
    except Exception as exc:
        return f"# unreadable notebook: {exc}"


def ingest_code(paper_id: str, folder: Path) -> tuple[list[Chunk], list[dict]]:
    """Chunk source files in stable line windows."""
    chunks: list[Chunk] = []
    scripts: list[dict] = []
    for path in sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in CODE_EXT):
        rel = path.relative_to(folder).as_posix()
        if any(part.startswith(".") for part in path.parts):
            continue
        text = _notebook_text(path) if path.suffix.lower() == ".ipynb" else path.read_text(
            encoding="utf-8", errors="replace")
        lines = text.splitlines()
        for start in range(0, len(lines), WINDOW):
            end = min(start + WINDOW, len(lines))
            chunks.append(Chunk(
                id=f"{paper_id}:file:{rel}:L{start + 1}-{end}", paper_id=paper_id, kind="code",
                text="\n".join(lines[start:end])[:12000], file=rel,
                line_start=start + 1, line_end=end,
                label=f"{rel}:L{start + 1}-{end}",
                meta={"language": path.suffix.lower().lstrip(".")},
            ))
        scripts.append({"path": rel, "language": path.suffix.lower().lstrip("."),
                        "lines": len(lines)})
    return chunks, scripts
