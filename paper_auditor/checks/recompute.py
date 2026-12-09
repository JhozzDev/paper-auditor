"""Independent recomputation of descriptive values from supplied datasets.

Only unambiguous matches count: the claim value's context must contain the
column name, across exactly one numeric column. Anything else is cannot_run
or no check at all — never a guessed match. A performed recomputation sets
Claim.reanalyzed; only then may reproduction be claimed.
"""
from __future__ import annotations

import re
from pathlib import Path

from ..schema import Check, CheckStatus, Chunk, Citation, Claim
from ..verify_citations import verify_citations
from .numeric import parse_number

TOKEN_RE = re.compile(r"[a-z0-9]+")
AMBIGUOUS = re.compile(r"\b(?:approximately|about|adjusted|unadjusted|subset|crude)\b",
                       re.IGNORECASE)
ROLES = {"mean", "sd", "n"}


def _tokens(text: str) -> set[str]:
    return set(TOKEN_RE.findall((text or "").lower()))


def _tol(decimals: int) -> float:
    return 0.5 * 10 ** (-decimals)


def _load_frame(path: Path, ext: str):
    import pandas as pd

    if ext == ".csv":
        return {path.stem: pd.read_csv(path, low_memory=False, encoding="utf-8-sig")}
    if ext == ".tsv":
        return {path.stem: pd.read_csv(path, sep="\t", low_memory=False,
                                       encoding="utf-8-sig")}
    if ext in {".xlsx", ".xls"}:
        return pd.read_excel(path, sheet_name=None)
    if ext == ".json":
        return {path.stem: pd.read_json(path)}
    if ext == ".parquet":
        return {path.stem: pd.read_parquet(path)}
    return {}


def run_recompute_checks(claims: list[Claim], chunks: list[Chunk], folder,
                         files: list[dict] | None = None
                         ) -> tuple[list[Check], dict[str, list[Check]]]:
    """Recompute mean/sd/n per claim from supplied tabular data, when unambiguous."""
    folder = Path(folder)
    by_id = {chunk.id: chunk for chunk in chunks}
    if not any(value.role in ROLES and value.context
               for claim in claims for value in claim.values):
        return [], {}  # nothing recomputable: do not re-read every dataset
    entries = []
    if files:
        entries = [(str(item.get("path", "")), int(item.get("size", 0)))
                   for item in files if item.get("category") == "data"]
    else:
        for sub in ("data", "supplements"):
            root = folder / sub
            if root.is_dir():
                entries.extend((path.relative_to(folder).as_posix(), path.stat().st_size)
                               for path in sorted(root.rglob("*")) if path.is_file())
    cache: dict[str, list] = {}

    def datasets():
        loaded = []
        for rel, _size in entries:
            if rel not in cache:
                try:
                    frames = _load_frame(folder / rel, Path(rel).suffix.lower())
                except Exception:
                    frames = {}
                cache[rel] = [(rel, str(sheet), frame) for sheet, frame in frames.items()]
            loaded.extend(cache[rel])
        return loaded

    all_checks: list[Check] = []
    indexed: dict[str, list[Check]] = {}
    for claim in claims:
        try:
            produced = _recompute_claim(claim, by_id, datasets())
        except Exception as exc:  # never abort the review on one claim
            produced = [Check(name="data_recomputation", status=CheckStatus.cannot_run,
                              scope="verification",
                              detail=f"recomputation error: {type(exc).__name__}: {exc}")]
        for item in produced:
            all_checks.append(item)
            indexed.setdefault(claim.id, []).append(item)
    return all_checks, indexed


def _recompute_claim(claim: Claim, by_id: dict, datasets: list) -> list[Check]:
    results: list[Check] = []
    claim_cites, _ = verify_citations(claim.citations, by_id)
    import pandas as pd

    for value in claim.values:
        if value.role not in ROLES or not value.context:
            continue
        parsed = parse_number(value.value)
        if not parsed:
            continue
        context_tokens = _tokens(value.context)
        candidates = []
        seen_keys = set()
        for rel, sheet, frame in datasets:
            try:
                columns = list(frame.columns)
            except Exception:
                continue
            for column in columns:
                col_tokens = _tokens(str(column))
                key = (rel, str(sheet), str(column))
                if col_tokens and col_tokens <= context_tokens and key not in seen_keys:
                    seen_keys.add(key)
                    candidates.append((rel, str(sheet), str(column), frame[column]))
        if not candidates:
            continue
        if len(candidates) > 1:
            names = ", ".join(f"{rel}[{col}]" for rel, _s, col, _series in candidates)
            results.append(Check(
                name="data_recomputation", status=CheckStatus.cannot_run,
                scope="verification", citations=claim_cites[:1],
                detail=f"claim={claim.id}; method=descriptive recomputation; "
                       f"ambiguous column match ({names}); not recomputed"))
            continue
        rel, sheet, column, series = candidates[0]
        numeric = pd.to_numeric(series, errors="coerce").dropna()
        detail_head = (f"dataset={rel} [{sheet}]; variable={column}; "
                       f"claim={claim.id}; method=")
        if len(numeric) == 0 or (value.role == "sd" and len(numeric) < 2):
            results.append(Check(
                name="data_recomputation", status=CheckStatus.cannot_run,
                scope="verification", citations=claim_cites[:1],
                detail=detail_head + "no numeric values in matched column; not recomputed"))
            continue
        if value.role == "mean":
            computed, method = float(numeric.mean()), "sample mean (complete cases)"
        elif value.role == "sd":
            computed, method = float(numeric.std(ddof=1)), "sample SD ddof=1 (complete cases)"
        else:  # n
            computed, method = float(len(numeric)), "non-missing count in column"
        reported, decimals = parsed
        tol = _tol(decimals)
        diff = abs(computed - reported)
        claim.reanalyzed = True  # an independent calculation really happened
        if diff <= tol:
            status, note = CheckStatus.passed, "matches reported value"
        elif AMBIGUOUS.search(value.context or ""):
            status, note = CheckStatus.cannot_run, "definitions may differ (filtered/adjusted subset?)"
        else:
            status, note = CheckStatus.failed, "discrepancy detected against supplied data"
        results.append(Check(
            name="data_recomputation", status=status, scope="verification",
            citations=claim_cites[:1], value=computed, expected=reported, tolerance=tol,
            detail=(f"{detail_head}{method}; assumptions=column is the reported variable, "
                    f"complete cases; n_used={len(numeric)}; computed={computed:.6g}; "
                    f"reported={reported:g}; difference={diff:.6g}; tolerance={tol:g}; {note}")))
    return results
