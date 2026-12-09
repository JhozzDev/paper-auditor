"""Pure-code numeric checks: every finding cites a code-verified literal quote.

No LLM, no network, no paper-specific constants. Insufficient evidence always
produces `cannot_run` with the reason; a check failure never aborts the review.
"""
from __future__ import annotations

import re

from .schema import Check, CheckStatus, Chunk, Citation, Claim
from .verify_citations import verify_citations

NUMBER_RE = re.compile(r"[-+]?\d+(?:[.,]\d+)*(?:[eE][-+]?\d+)?")
ROWS_RE = re.compile(r"(\d+)\s+rows?", re.IGNORECASE)
DATA_KINDS = {"sheet", "table"}


def _number(value) -> float | None:
    if value is None:
        return None
    text = str(value).replace(",", "").replace("%", "")
    match = NUMBER_RE.search(text)
    if not match:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def _close(left: float, right: float) -> bool:
    return abs(left - right) <= max(1e-6, 0.005 * abs(right))


def _values(claim: Claim, *roles: str):
    return [item for item in claim.values if not roles or item.role in roles]


def _claim_cites(claim: Claim, by_id: dict) -> list[Citation]:
    valid, _ = verify_citations(claim.citations, by_id)
    return valid


def _data_cites(chunks: list[Chunk], by_id: dict) -> list[Citation]:
    cites = [Citation(chunk_id=chunk.id, quote=chunk.text[:240].strip())
             for chunk in chunks if chunk.kind in DATA_KINDS and chunk.text.strip()]
    valid, _ = verify_citations(cites, by_id)
    return valid


def _result(name: str, status: CheckStatus, detail: str,
            citations: list[Citation], **extra) -> Check:
    if not citations:
        return Check(name=name, status=CheckStatus.cannot_run,
                     detail=f"{detail}; no verified citation was available", scope="verification")
    return Check(name=name, status=status, detail=detail, citations=citations[:3],
                 scope="verification", **extra)


def _traceable(claims: list[Claim], chunks: list[Chunk], by_id: dict) -> Check:
    name = "numeric_values_traceable"
    missing: list[str] = []
    checked = 0
    cites: list[Citation] = []
    for claim in claims:
        valid = _claim_cites(claim, by_id)
        cites.extend(valid)
        if not valid:
            continue
        quotes = " ".join(cite.quote for cite in valid)
        for value in _values(claim):
            checked += 1
            if str(value.value).strip() not in quotes and value.value.replace(",", "") not in quotes:
                missing.append(f"{claim.id}:{value.role}={value.value}")
    if not cites:
        return _result(name, CheckStatus.cannot_run, "No verified claim citations", cites)
    if not checked:
        return _result(name, CheckStatus.cannot_run,
                       "No typed reported_values were available", cites)
    if missing:
        return _result(name, CheckStatus.failed,
                       "Values absent from the verified quotes: " + ", ".join(missing[:8]),
                       cites)
    return _result(name, CheckStatus.passed,
                   f"All {checked} typed values occur in verified quotes", cites)


def _ci_order(claims: list[Claim], chunks: list[Chunk], by_id: dict) -> Check:
    name = "confidence_interval_order"
    cites: list[Citation] = []
    problems: list[str] = []
    compared = 0
    for claim in claims:
        values = _values(claim)
        low = next((v for v in values if v.role == "ci_low"), None)
        high = next((v for v in values if v.role == "ci_high"), None)
        est = next((v for v in values if v.role in {"estimate", "mean"}), None)
        if not (low and high and est):
            continue
        lo, hi, point = _number(low.value), _number(high.value), _number(est.value)
        if None in (lo, hi, point):
            problems.append(f"{claim.id}: unparseable interval")
            continue
        compared += 1
        cites.extend(_claim_cites(claim, by_id))
        if not (lo <= point <= hi):
            problems.append(f"{claim.id}: {lo} <= {point} <= {hi} is false")
    if not compared and not problems:
        return _result(name, CheckStatus.cannot_run,
                       "No claim reports an estimate with both CI bounds", cites)
    if problems:
        return _result(name, CheckStatus.failed, "; ".join(problems[:8]), cites)
    return _result(name, CheckStatus.passed,
                   f"{compared} interval(s) ordered low <= estimate <= high", cites)


def _bounded(claims: list[Claim], chunks: list[Chunk], by_id: dict,
             role: str, lower: float, upper: float, name: str) -> Check:
    cites: list[Citation] = []
    problems: list[str] = []
    compared = 0
    for claim in claims:
        for value in _values(claim, role):
            number = _number(value.value)
            if number is None:
                problems.append(f"{claim.id}: unparseable {role}")
                continue
            compared += 1
            cites.extend(_claim_cites(claim, by_id))
            if not (lower <= number <= upper):
                problems.append(f"{claim.id}: {role}={number} outside [{lower}, {upper}]")
    if not compared:
        return _result(name, CheckStatus.cannot_run,
                       f"No parseable {role} value was reported", cites)
    if problems:
        return _result(name, CheckStatus.failed, "; ".join(problems[:8]), cites)
    return _result(name, CheckStatus.passed,
                   f"{compared} {role} value(s) inside [{lower}, {upper}]", cites)


def _sample_size(claims: list[Claim], chunks: list[Chunk], by_id: dict) -> Check:
    name = "sample_size_vs_data_profile"
    data = [chunk for chunk in chunks if chunk.kind == "sheet" and chunk.text.strip()]
    cites = _data_cites(data, by_id)
    if not data or not cites:
        return _result(name, CheckStatus.cannot_run,
                       "No readable tabular profile with a verified quote", cites)
    rows = [int(match.group(1)) for chunk in data
            for match in [ROWS_RE.search(chunk.text)] if match]
    if not rows:
        return _result(name, CheckStatus.cannot_run,
                       "Data profiles do not state a row count", cites)
    claims_n = [(claim, value) for claim in claims for value in _values(claim, "n")
                if _number(value.value) is not None]
    if not claims_n:
        return _result(name, CheckStatus.cannot_run,
                       "No claim reports a typed sample size", cites)
    mismatches = []
    for claim, value in claims_n:
        number = _number(value.value)
        cites.extend(_claim_cites(claim, by_id))
        if not any(_close(number, row) for row in rows):
            mismatches.append(f"{claim.id}: n={number} vs rows={rows[:4]}")
    if mismatches:
        return _result(name, CheckStatus.failed, "; ".join(mismatches[:8]), cites)
    return _result(name, CheckStatus.passed,
                   "Reported sample sizes match a supplied data profile", cites)


def _estimate_in_tables(claims: list[Claim], chunks: list[Chunk], by_id: dict) -> Check:
    name = "estimate_in_supplied_tables"
    tables = [chunk for chunk in chunks if chunk.kind in DATA_KINDS and chunk.text.strip()]
    cells = [_number(token) for chunk in tables for token in NUMBER_RE.findall(chunk.text)]
    cells = [cell for cell in cells if cell is not None]
    cites = _data_cites(tables, by_id)
    if not cells or not cites:
        return _result(name, CheckStatus.cannot_run,
                       "No parseable numeric cells in the supplied tables", cites)
    cites = list(cites)
    found: list[str] = []
    absent: list[str] = []
    for claim in claims:
        for value in _values(claim, "estimate", "mean"):
            number = _number(value.value)
            if number is None:
                continue
            cites.extend(_claim_cites(claim, by_id))
            (found if any(_close(number, cell) for cell in cells) else absent).append(
                f"{claim.id}:{value.role}={number}")
    if not found and not absent:
        return _result(name, CheckStatus.cannot_run,
                       "No parseable estimate/mean values in claims", cites)
    if absent:
        return _result(name, CheckStatus.failed,
                       "Values absent from table cells: " + ", ".join(absent[:8]), cites)
    return _result(name, CheckStatus.passed,
                   f"{len(found)} value(s) found in supplied table cells", cites)


CHECKS = (_traceable, _ci_order,
          lambda c, ch, by: _bounded(c, ch, by, "p_value", 0.0, 1.0,
                                     "p_value_range"),
          lambda c, ch, by: _bounded(c, ch, by, "percent", 0.0, 100.0,
                                     "percent_range"),
          _sample_size, _estimate_in_tables)


def run_numeric_audit(claims: list[Claim], chunks: list[Chunk]) -> list[Check]:
    """Run each pure-code check independently; a failure never aborts the review."""
    by_id = {chunk.id: chunk for chunk in chunks}
    results: list[Check] = []
    for check in CHECKS:
        name = getattr(check, "__name__", "numeric_check")
        try:
            results.append(check(claims, chunks, by_id))
        except Exception as exc:
            results.append(Check(name=name, status=CheckStatus.cannot_run,
                                 detail=f"check error: {type(exc).__name__}: {exc}",
                                 scope="verification"))
    # Even a cannot_run finding carries one verified literal quote when any exists.
    fallback, _ = verify_citations(
        [Citation(chunk_id=chunk.id, quote=chunk.text[:240].strip())
         for chunk in chunks if chunk.kind in {"text", "readme"} and chunk.text.strip()],
        by_id)
    for check in results:
        if not check.citations and fallback:
            check.citations = fallback[:1]
    return results
