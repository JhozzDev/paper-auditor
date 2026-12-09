
"""Deterministic numerical checks against supplied CSV files.

Configuration file: numeric_checks.json in the paper folder.

Supported operations:
- compare: compare a CSV cell against an expected numeric value.
- calculate_ratio: calculate numerator / denominator * multiplier.
- calculate_percentage: calculate numerator / denominator * 100.

A calculated value is not automatically a passed scientific claim.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

from paper_auditor.schema import NumericCheckResult, NumericVerification


VALID_STATUSES = {
    "passed", "failed", "calculated",
    "not_comparable", "not_available", "error",
}


def _number(value: Any) -> float:
    if value is None or str(value).strip() == "":
        raise ValueError("Numeric value is empty.")
    result = float(str(value).replace(",", "").strip())
    if not math.isfinite(result):
        raise ValueError(f"Non-finite numeric value: {value}")
    return result


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _find_row(rows: list[dict[str, str]], row_match: dict[str, Any]) -> dict[str, str]:
    matches = [
        row for row in rows
        if all(str(row.get(key, "")).strip() == str(value).strip()
               for key, value in row_match.items())
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one matching row; found {len(matches)} "
            f"for row_match={row_match!r}"
        )
    return matches[0]


def _result(
    item: dict[str, Any],
    status: str,
    *,
    observed: Any = None,
    difference: float | None = None,
    explanation: str | None = None,
    source_file: str | None = None,
) -> NumericCheckResult:
    if status not in VALID_STATUSES:
        status = "error"

    return NumericCheckResult(
        check_id=str(item.get("check_id", "unnamed-check")),
        claim_id=item.get("claim_id"),
        description=str(item.get("description", "")),
        status=status,
        expected=item.get("expected"),
        observed=observed,
        difference=difference,
        tolerance=item.get("tolerance"),
        source_file=source_file or item.get("source_file"),
        source_location=item.get("source_location") or {},
        explanation=explanation,
    )


def _run_one(item: dict[str, Any], paper_folder: Path) -> NumericCheckResult:
    operation = item.get("operation", "compare")
    source_file = item.get("source_file")

    try:
        if operation in {"compare", "calculate_ratio", "calculate_percentage"}:
            if not source_file:
                return _result(
                    item, "not_available",
                    explanation="No source_file was configured."
                )

            path = (paper_folder / source_file).resolve()
            root = paper_folder.resolve()

            # Prevent configuration paths from escaping the paper directory.
            if root not in path.parents and path != root:
                return _result(
                    item, "error",
                    explanation="The configured source_file is outside the paper folder."
                )

            if not path.is_file():
                return _result(
                    item, "not_available",
                    explanation=f"Source file not found: {source_file}",
                    source_file=source_file,
                )

            rows = _read_csv(path)
            row = _find_row(rows, item.get("row_match") or {})

            if operation == "compare":
                column = item.get("column")
                if not column or column not in row:
                    return _result(
                        item, "not_available",
                        explanation=f"Column not found: {column}",
                        source_file=source_file,
                    )

                observed = _number(row[column])
                expected = _number(item["expected"])
                tolerance = _number(item.get("tolerance", 0))
                difference = abs(observed - expected)
                status = "passed" if difference <= tolerance else "failed"

                return _result(
                    item, status,
                    observed=observed,
                    difference=difference,
                    explanation=(
                        f"Observed {observed}; expected {expected}; "
                        f"absolute difference {difference}; tolerance {tolerance}."
                    ),
                    source_file=source_file,
                )

            numerator_column = item.get("numerator_column")
            denominator_column = item.get("denominator_column")
            if numerator_column not in row or denominator_column not in row:
                return _result(
                    item, "not_available",
                    explanation="Numerator or denominator column was not found.",
                    source_file=source_file,
                )

            numerator = _number(row[numerator_column])
            denominator = _number(row[denominator_column])
            if denominator == 0:
                return _result(
                    item, "not_comparable",
                    explanation="Denominator is zero.",
                    source_file=source_file,
                )

            multiplier = _number(item.get(
                "multiplier", 100 if operation == "calculate_percentage" else 1
            ))
            observed = numerator / denominator * multiplier

            expected = item.get("expected")
            if expected is None:
                return _result(
                    item, "calculated",
                    observed=observed,
                    explanation=(
                        f"Calculated {numerator} / {denominator} * "
                        f"{multiplier} = {observed}. No expected value was supplied."
                    ),
                    source_file=source_file,
                )

            expected_number = _number(expected)
            tolerance = _number(item.get("tolerance", 0))
            difference = abs(observed - expected_number)
            status = "passed" if difference <= tolerance else "failed"

            return _result(
                item, status,
                observed=observed,
                difference=difference,
                explanation=(
                    f"Calculated {observed}; expected {expected_number}; "
                    f"absolute difference {difference}; tolerance {tolerance}."
                ),
                source_file=source_file,
            )

        return _result(
            item, "not_comparable",
            explanation=f"Unsupported operation: {operation}",
        )

    except (KeyError, TypeError, ValueError, OSError, csv.Error) as exc:
        return _result(
            item, "error",
            explanation=f"{type(exc).__name__}: {exc}",
            source_file=source_file,
        )


def verify_numeric_checks(paper_folder: str | Path) -> NumericVerification:
    """Load numeric_checks.json and execute its configured checks."""
    folder = Path(paper_folder)
    config_path = folder / "numeric_checks.json"

    if not config_path.is_file():
        return NumericVerification(
            status="not_available",
            summary={
                "total_checks": 0,
                "passed": 0,
                "failed": 0,
                "calculated": 0,
                "not_comparable": 0,
                "not_available": 0,
                "error": 0,
            },
            checks=[],
        )

    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        items = config.get("checks", [])
        if not isinstance(items, list):
            raise ValueError("'checks' must be a JSON array.")

        results = [
            _run_one(item, folder) if isinstance(item, dict)
            else NumericCheckResult(
                check_id=f"invalid-{index + 1}",
                description="Invalid check configuration.",
                status="error",
                explanation="Each check must be a JSON object.",
            )
            for index, item in enumerate(items)
        ]

        counts = {
            status: sum(result.status == status for result in results)
            for status in VALID_STATUSES
        }
        summary = {
            "total_checks": len(results),
            "passed": counts["passed"],
            "failed": counts["failed"],
            "calculated": counts["calculated"],
            "not_comparable": counts["not_comparable"],
            "not_available": counts["not_available"],
            "error": counts["error"],
        }

        return NumericVerification(
            status="completed",
            summary=summary,
            checks=results,
        )

    except Exception as exc:
        return NumericVerification(
            status="error",
            summary={
                "total_checks": 0,
                "passed": 0,
                "failed": 0,
                "calculated": 0,
                "not_comparable": 0,
                "not_available": 0,
                "error": 1,
            },
            checks=[
                NumericCheckResult(
                    check_id="numeric-config",
                    description="Load numerical verification configuration.",
                    status="error",
                    explanation=f"{type(exc).__name__}: {exc}",
                )
            ],
        )
