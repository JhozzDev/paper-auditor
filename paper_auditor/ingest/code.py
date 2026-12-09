"""Code files -> file:line chunks; static inspection and opt-in execution.

Code is never executed unless ALLOW_CODE_EXECUTION=1: then each script runs
in a subprocess with a timeout, secrets scrubbed from the environment, and
captured logs. Merely running code never marks a result as reproduced.
"""
from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from ..schema import Chunk

CODE_EXT = {".py", ".r", ".rmd", ".sh", ".bash", ".ps1", ".jl", ".m", ".ipynb"}
WINDOW = 60
FILE_RE = re.compile(r"""['\"]([^'\"]+\.(?:csv|tsv|xlsx|xls|json|txt|rda|rds|parquet|pdf|png|jpg|tsv))['\"]""",
                     re.IGNORECASE)
READ_RE = re.compile(r"\b(?:read\w*|loads?|opens?|downloads?|imports?|scans?|fread\w*)",
                     re.IGNORECASE)
WRITE_RE = re.compile(r"\b(?:writes?|saves?|exports?|to_csv|to_excel|to_json|ggsave|dumps?|outputs?)",
                      re.IGNORECASE)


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


def inspect_script(text: str, ext: str) -> dict:
    """Dependencies and input/output file references, extracted statically."""
    deps: set[str] = set()
    if ext == ".py":
        try:
            tree = ast.parse(text)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    deps.update(alias.name.split(".")[0] for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    deps.add(node.module.split(".")[0])
        except SyntaxError:
            deps.update(re.findall(r"^\s*(?:import|from)\s+([\w.]+)", text, re.MULTILINE))
    if ext in {".r", ".rmd"}:
        deps.update(re.findall(r"\b(?:library|require)\s*\(\s*['\"]?([\w.]+)", text))
        deps.update(re.findall(r"([\w.]+)::[\w.]+", text))
    if ext == ".jl":
        deps.update(re.findall(r"^\s*using\s+([\w.]+)", text, re.MULTILINE))
    inputs: set[str] = set()
    outputs: set[str] = set()
    for line in text.splitlines():
        for ref in FILE_RE.findall(line):
            if WRITE_RE.search(line):
                outputs.add(ref)
            elif READ_RE.search(line):
                inputs.add(ref)
    return {"dependencies": sorted(deps), "inputs": sorted(inputs),
            "outputs": sorted(outputs)}


def execute_script(path: str | Path, folder: str | Path, timeout_s: float = 120.0) -> dict:
    """Run one script (opt-in only): subprocess, timeout, secrets scrubbed."""
    path = Path(path)
    folder = Path(folder)
    ext = path.suffix.lower()
    if ext == ".py":
        command = [sys.executable, str(path)]
    elif ext in {".r", ".rmd"}:
        rscript = shutil.which("Rscript")
        if not rscript:
            return {"path": path.name, "status": "error", "exit_code": None,
                    "stdout": "", "stderr": "Rscript is not available",
                    "duration_s": 0.0}
        command = [rscript, str(path)]
    else:
        return {"path": path.name, "status": "error", "exit_code": None,
                "stdout": "", "stderr": f"unsupported script type {ext}",
                "duration_s": 0.0}
    env = {key: value for key, value in os.environ.items()
           if not any(mark in key.upper() for mark in ("API_KEY", "SECRET", "TOKEN"))}
    started = time.perf_counter()
    try:
        done = subprocess.run(command, cwd=str(folder), env=env, capture_output=True,
                              text=True, timeout=max(1.0, timeout_s))
        return {"path": path.name,
                "status": "executed" if done.returncode == 0 else "failed",
                "exit_code": done.returncode, "stdout": done.stdout[:2000],
                "stderr": done.stderr[:2000],
                "duration_s": round(time.perf_counter() - started, 3)}
    except subprocess.TimeoutExpired as exc:
        return {"path": path.name, "status": "timeout", "exit_code": None,
                "stdout": (exc.stdout or "")[:2000] if isinstance(exc.stdout, str) else "",
                "stderr": (exc.stderr or "")[:2000] if isinstance(exc.stderr, str) else "",
                "duration_s": round(time.perf_counter() - started, 3)}


def ingest_code(paper_id: str, folder: Path) -> tuple[list[Chunk], list[dict]]:
    """Chunk source files in stable line windows; record static inspection."""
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
        info = inspect_script(text, ".py" if path.suffix.lower() == ".ipynb" else path.suffix.lower())
        scripts.append({"path": rel, "language": path.suffix.lower().lstrip("."),
                        "lines": len(lines), **info})
    return chunks, scripts
