"""
Stage 2: deterministic numerical verification for scientific-paper dossiers.

This module deliberately does NOT use an LLM.
It checks whether values reported in a claim can be found in structured CSV
evidence, while preserving an explicit distinction between a numeric match
and scientific verification.

Usage:
    python stage2_verifier.py \
        --dossier path/to/dossier.json \
        --paper-dir path/to/paper_folder \
        --output path/to/stage2_results.json

Important:
- A numeric match is not proof that the scientific result is correct.
- This first version only verifies claims when a CSV row can be matched
  unambiguously using the claim's values and context.
- Ambiguous matches are reported as not_comparable, not passed.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


STATUSES = {"passed", "failed", "not_comparable", "cannot_run"}


@dataclass
class NumericCheck:
    claim_id: str
    check_type: str
    reported_value: float | None
    observed_value: float | None
    source: str | None
    source_row: int | None
    source_column: str | None
    difference: float | None
    tolerance: float
    status: str
    method: str
    detail: str

    def __post_init__(self):
        if self.status not in STATUSES:
            raise ValueError(f"Invalid status: {self.status}")


def numeric_value(value: Any) -> float | None:
    """Parse a numeric value without interpreting arbitrary text as a number."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, (int, float)):
        return float(value)

    raw = str(value).strip().replace(",", "")
    if not raw:
        return None

    # Handle values such as "P = 0.49", "0.900*", "≤2.6%" and "17.7±2.7".
    raw = raw.replace("≤", "").replace("≥", "").replace("%", "")
    match = re.search(r"(?<![A-Za-z])[-+]?(?:\d+\.\d+|\d+|\.\d+)(?:[eE][-+]?\d+)?", raw)
    if not match:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def close_enough(a: float, b: float, tolerance: float) -> bool:
    return abs(a - b) <= tolerance


def normalize(text: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def load_csv_files(paper_dir: Path) -> list[tuple[Path, pd.DataFrame]]:
    """Load CSV files under the paper directory; unreadable files are skipped."""
    loaded = []
    for path in sorted(paper_dir.rglob("*.csv")):
        try:
            df = pd.read_csv(path)
            if not df.empty:
                loaded.append((path, df))
        except Exception as exc:
            print(f"[WARN] Could not read {path}: {exc}")
    return loaded


def flatten_claim_values(claim: dict[str, Any]) -> list[dict[str, Any]]:
    """Use the dossier's structured values; fall back to reported_values."""
    values = claim.get("values") or []
    parsed = []
    for item in values:
        value = numeric_value(item.get("value"))
        if value is not None:
            parsed.append({
                "role": str(item.get("role", "")).lower(),
                "value": value,
                "unit": str(item.get("unit", "")),
                "context": str(item.get("context", "")),
            })

    if not parsed:
        for raw in claim.get("reported_values") or []:
            value = numeric_value(raw)
            if value is not None:
                parsed.append({
                    "role": "",
                    "value": value,
                    "unit": "",
                    "context": "",
                })
    return parsed


def claim_context(claim: dict[str, Any]) -> str:
    parts = [
        claim.get("statement", ""),
        claim.get("section", ""),
        claim.get("claim_kind", ""),
    ]
    parts.extend(v.get("context", "") for v in claim.get("values") or [])
    return normalize(" ".join(map(str, parts)))


def row_text(row: pd.Series) -> str:
    return normalize(" ".join(f"{col} {value}" for col, value in row.items()))


def role_column_hints(role: str) -> tuple[str, ...]:
    role = role.lower()
    hints = {
        "p_value": ("p", "pvalue", "p_value", "significance"),
        "estimate": ("c statistic", "c_statistic", "c statistic", "auc", "estimate"),
        "ci_low": ("lower", "ci_low", "lower_ci"),
        "ci_high": ("upper", "ci_high", "upper_ci"),
        "mean": ("mean",),
        "sd": ("sd", "standard deviation"),
        "percent": ("percent", "percentage", "reclassification"),
    }
    return hints.get(role, ())


def candidate_cells(df: pd.DataFrame, role: str) -> list[tuple[int, str, float]]:
    """Return numeric cells, prioritizing columns whose names fit the role."""
    hints = role_column_hints(role)
    cols = list(df.columns)
    ranked = sorted(
        cols,
        key=lambda c: (0 if any(h in normalize(c) for h in hints) else 1, str(c))
    )
    cells = []
    for row_idx, (_, row) in enumerate(df.iterrows(), start=1):
        for col in ranked:
            val = numeric_value(row[col])
            if val is not None:
                cells.append((row_idx, str(col), val))
    return cells


def verify_claim(
    claim: dict[str, Any],
    csv_files: list[tuple[Path, pd.DataFrame]],
    paper_dir: Path,
    tolerance: float = 0.001,
) -> dict[str, Any]:
    claim_id = str(claim.get("id", "UNKNOWN"))
    values = flatten_claim_values(claim)

    if not values:
        return {
            "claim_id": claim_id,
            "status": "cannot_run",
            "checks": [],
            "detail": "No structured numeric values were available in the claim.",
        }

    if not csv_files:
        return {
            "claim_id": claim_id,
            "status": "cannot_run",
            "checks": [],
            "detail": "No readable CSV evidence files were found.",
        }

    # Find a CSV row that contains every reported value. This is intentionally
    # conservative: values scattered across unrelated rows are not combined.
    row_candidates = []
    for path, df in csv_files:
        for row_idx, (_, row) in enumerate(df.iterrows(), start=1):
            cells = []
            for col, raw in row.items():
                val = numeric_value(raw)
                if val is not None:
                    cells.append((str(col), val))
            matched = []
            for item in values:
                hits = [
                    (col, val) for col, val in cells
                    if close_enough(item["value"], val, tolerance)
                ]
                matched.append(hits)
            if all(matched):
                row_candidates.append((path, row_idx, row, matched))

    if len(row_candidates) == 0:
        # Determine whether any individual expected value exists anywhere.
        found = []
        for item in values:
            hits = []
            for path, df in csv_files:
                for row_idx, (_, row) in enumerate(df.iterrows(), start=1):
                    for col, raw in row.items():
                        val = numeric_value(raw)
                        if val is not None and close_enough(item["value"], val, tolerance):
                            hits.append({
                                "source": str(path.relative_to(paper_dir)),
                                "row": row_idx,
                                "column": str(col),
                                "value": val,
                            })
            found.append({"reported_value": item["value"], "matches": hits})

        any_found = any(x["matches"] for x in found)
        status = "not_comparable" if any_found else "failed"
        return {
            "claim_id": claim_id,
            "status": status,
            "checks": found,
            "detail": (
                "Some values were found, but not together in one evidence row; "
                "the relationship between them cannot be established safely."
                if any_found else
                "None of the reported values were found in the supplied CSV files."
            ),
        }

    if len(row_candidates) > 1:
        return {
            "claim_id": claim_id,
            "status": "not_comparable",
            "checks": [],
            "detail": (
                f"{len(row_candidates)} rows contain all reported values. "
                "The matching evidence is ambiguous; add explicit table/row mapping."
            ),
        }

    path, row_idx, row, matched = row_candidates[0]
    checks = []
    for item, hits in zip(values, matched):
        # A single row can contain duplicate matching cells; require uniqueness.
        unique_hits = {(col, val) for col, val in hits}
        if len(unique_hits) != 1:
            checks.append(asdict(NumericCheck(
                claim_id=claim_id,
                check_type="numeric_comparison",
                reported_value=item["value"],
                observed_value=None,
                source=str(path.relative_to(paper_dir)),
                source_row=row_idx,
                source_column=None,
                difference=None,
                tolerance=tolerance,
                status="not_comparable",
                method="deterministic_csv_match",
                detail="Multiple candidate cells match this reported value.",
            )))
            continue

        col, observed = next(iter(unique_hits))
        diff = abs(item["value"] - observed)
        checks.append(asdict(NumericCheck(
            claim_id=claim_id,
            check_type="numeric_comparison",
            reported_value=item["value"],
            observed_value=observed,
            source=str(path.relative_to(paper_dir)),
            source_row=row_idx,
            source_column=col,
            difference=diff,
            tolerance=tolerance,
            status="passed" if diff <= tolerance else "failed",
            method="deterministic_csv_match",
            detail=f"Matched role={item['role'] or 'unspecified'}; context={item['context']}",
        )))

    statuses = {c["status"] for c in checks}
    overall = "passed" if statuses == {"passed"} else (
        "failed" if "failed" in statuses else "not_comparable"
    )
    return {
        "claim_id": claim_id,
        "status": overall,
        "checks": checks,
        "detail": (
            "All reported values matched within tolerance in one CSV row. "
            "This verifies numeric agreement only, not the scientific validity "
            "or correct interpretation of the result."
            if overall == "passed" else
            "At least one value could not be compared unambiguously."
        ),
    }


def run(dossier_path: Path, paper_dir: Path, output_path: Path, tolerance: float):
    with dossier_path.open("r", encoding="utf-8") as f:
        dossier = json.load(f)

    csv_files = load_csv_files(paper_dir)
    claims = dossier.get("claims", [])
    results = [
        verify_claim(claim, csv_files, paper_dir, tolerance)
        for claim in claims
    ]

    summary = {
        "paper_id": dossier.get("paper_id"),
        "stage": 2,
        "verification_type": "deterministic_numeric_cross_check",
        "llm_used_for_numeric_verdicts": False,
        "csv_files_loaded": [
            {
                "path": str(path.relative_to(paper_dir)),
                "rows": int(len(df)),
                "columns": [str(c) for c in df.columns],
            }
            for path, df in csv_files
        ],
        "summary": {
            status: sum(1 for r in results if r["status"] == status)
            for status in sorted(STATUSES)
        },
        "claim_results": results,
        "limitations": [
            "A numeric match does not establish scientific correctness.",
            "The first version only matches all reported values within a single CSV row.",
            "Ambiguous or cross-row evidence requires explicit claim-to-table mapping.",
            "PDF tables and figures are not independently parsed by this module.",
            "No statistical model is re-fitted or reproduced.",
        ],
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(json.dumps(summary["summary"], indent=2))
    print(f"Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Stage 2 numeric verifier")
    parser.add_argument("--dossier", required=True, type=Path)
    parser.add_argument("--paper-dir", required=True, type=Path)
    parser.add_argument("--output", default=Path("stage2_results.json"), type=Path)
    parser.add_argument("--tolerance", default=0.001, type=float)
    args = parser.parse_args()

    if not args.dossier.exists():
        raise SystemExit(f"Dossier not found: {args.dossier}")
    if not args.paper_dir.exists():
        raise SystemExit(f"Paper directory not found: {args.paper_dir}")

    run(args.dossier, args.paper_dir, args.output, args.tolerance)


if __name__ == "__main__":
    main()
