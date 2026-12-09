"""Cross-document consistency checks in pure code.

Compare the same reported number across abstract, results, discussion, tables and
supplements. Every finding cites a literal quote re-verified by verify_citations.
Ambiguous contexts become `cannot_run`, never an accusation against the authors.
"""
from __future__ import annotations

import re

from ..schema import Check, CheckStatus, Chunk, Citation, Claim
from ..verify_citations import verify_citations
from .numeric import parse_number

NUMBER_RE = re.compile(r"[-+]?\d[\d,]*(?:[.,]\d+)?(?:[eE][-+]?\d+)?%?")
WORDS_RE = re.compile(r"[a-z]{4,}")
AMBIGUOUS_RE = re.compile(r"\b(?:approximately|about|roughly|adjusted|unadjusted|"
                          r"different population|subset|crude|may differ)\b", re.IGNORECASE)
BOUNDARY_RE = re.compile(r"\b(?:confidence interval|confidence intervals|\bCI\b|ci\b)"
                         r"|[\d.,]?\s*(?:to|–|—)\s*[\d.,]", re.IGNORECASE)
GENERIC = {"diabetes", "study", "cohort", "score", "risk", "subjects", "patients",
           "years", "group", "adults", "model", "data", "table", "figure",
           "results", "abstract", "methods", "analysis", "significant",
           "confidence", "interval", "reported", "number", "total"}


def _group(chunk: Chunk) -> str:
    section = (chunk.section or "").lower()
    if chunk.kind in {"table", "figure"}:
        return "tables/figures"
    if "abstract" in section:
        return "abstract"
    if "result" in section:
        return "results"
    if "discussion" in section:
        return "discussion"
    if "method" in section:
        return "methods"
    if chunk.kind in {"supplement", "sheet"}:
        return "supplements"
    return "other"


def _words(text: str) -> set[str]:
    return set(WORDS_RE.findall(text.lower()))


def _tolerance(decimals_a: int, decimals_b: int) -> float:
    return 0.5 * 10 ** (-decimals_a) + 0.5 * 10 ** (-decimals_b)


def _is_reference(text: str, start: int, end: int) -> bool:
    before = text[start - 1] if start else ""
    after = text[end] if end < len(text) else ""
    return before.isalpha() or after.isalpha() or (before in ".:);" and after in " \n")


def _comparable(raw: str, parsed: tuple[float, int], token: str,
                observed: tuple[float, int]) -> bool:
    """Same precision and same unit style; avoids 'type 2' matching 1.12."""
    if parsed[1] != observed[1]:
        return False
    return raw.strip().endswith("%") == token.strip().endswith("%")


def _claim_values(claim: Claim):
    typed = [(item.value, item.context) for item in claim.values
             if item.context and parse_number(item.value)]
    if typed:
        return typed
    return [(raw, claim.statement) for raw in claim.reported_values if parse_number(raw)]


def _claim_sources(claim: Claim, by_id: dict) -> set[str]:
    return {cid for cid in claim.source_chunk_ids if cid in by_id} | {
        cite.chunk_id for cite in claim.citations if cite.chunk_id in by_id}


def run_consistency_checks(claims: list[Claim], chunks: list[Chunk]
                           ) -> tuple[list[Check], dict[str, list[Check]]]:
    """Return checks plus a claim-id index; a bad claim never aborts the run."""
    by_id = {chunk.id: chunk for chunk in chunks}
    all_checks: list[Check] = []
    indexed: dict[str, list[Check]] = {}
    for claim in claims:
        try:
            produced = _check_claim(claim, chunks, by_id)
        except Exception as exc:
            produced = [Check(name="cross_document_consistency", status=CheckStatus.cannot_run,
                              scope="verification",
                              detail=f"check error: {type(exc).__name__}: {exc}")]
        for item in produced:
            all_checks.append(item)
            indexed.setdefault(claim.id, []).append(item)
    return all_checks, indexed


def _check_claim(claim: Claim, chunks: list[Chunk], by_id: dict) -> list[Check]:
    sources = _claim_sources(claim, by_id)
    source_groups = {_group(by_id[cid]) for cid in sources}
    claim_cites, _ = verify_citations(claim.citations, by_id)
    results: list[Check] = []
    seen: set[tuple[str, str, str]] = set()
    for raw, context in _claim_values(claim):
        parsed = parse_number(raw)
        if not parsed or not context:
            continue
        value, decimals = parsed
        keywords = _words(context)
        if context == claim.statement:
            index = claim.statement.find(raw)
            if index >= 0:
                keywords = _words(claim.statement[max(0, index - 50):
                                                  index + len(raw) + 50])
        keywords = {word for word in keywords if word not in GENERIC}
        if not keywords:
            continue
        discrepancy = False
        for chunk in chunks:
            if chunk.id in sources:
                continue
            group = _group(chunk)
            if group in source_groups:
                continue
            found = False
            for match in NUMBER_RE.finditer(chunk.text):
                observed = parse_number(match.group(0))
                if (_is_reference(chunk.text, match.start(), match.end())
                        or not observed
                        or not _comparable(raw, parsed, match.group(0), observed)):
                    continue
                local = chunk.text[max(0, match.start() - 40):
                                   min(len(chunk.text), match.end() + 40)]
                if not keywords & {word for word in _words(local) if word not in GENERIC}:
                    continue
                tol = _tolerance(decimals, observed[1])
                if abs(value - observed[0]) > tol:
                    continue
                found = True
                quote = chunk.text[max(0, match.start() - 80):
                                   min(len(chunk.text), match.end() + 80)].strip()
                valid, _ = verify_citations(
                    [Citation(chunk_id=chunk.id, quote=quote)], by_id)
                key = (str(value), group, quote[:60])
                if not valid or key in seen:
                    continue
                seen.add(key)
                results.append(Check(
                    name="cross_document_consistency", status=CheckStatus.passed,
                    scope="verification", citations=claim_cites[:1] + valid[:1],
                    value=value, expected=observed[0], tolerance=tol,
                    detail=(f"numbers: claim={value:g}, {group}={observed[0]:g}; "
                            f"formula: same_metric(claim) == value in {group}; "
                            f"context overlap={sorted(keywords)[:4]}; internally consistent")))
                break
            if found or discrepancy:
                break  # one corroborating or discordant section per value is enough
            # A different number with the same context is a candidate, not an error.
            for match in NUMBER_RE.finditer(chunk.text):
                observed = parse_number(match.group(0))
                if (_is_reference(chunk.text, match.start(), match.end())
                        or not observed
                        or not _comparable(raw, parsed, match.group(0), observed)):
                    continue
                local = chunk.text[max(0, match.start() - 40):
                                   min(len(chunk.text), match.end() + 40)]
                if not keywords & {word for word in _words(local) if word not in GENERIC}:
                    continue
                tol = _tolerance(decimals, observed[1])
                if abs(value - observed[0]) <= tol:
                    continue
                quote = chunk.text[max(0, match.start() - 80):
                                   min(len(chunk.text), match.end() + 80)].strip()
                valid, _ = verify_citations(
                    [Citation(chunk_id=chunk.id, quote=quote)], by_id)
                key = (str(value), group, quote[:60])
                if not valid or key in seen:
                    continue
                seen.add(key)
                precise = (decimals >= 1 and observed[1] >= 1) or (
                    raw.strip().endswith("%") and match.group(0).strip().endswith("%"))
                status = (CheckStatus.cannot_run
                          if (AMBIGUOUS_RE.search(quote) or not precise
                              or BOUNDARY_RE.search(quote)
                              or len(NUMBER_RE.findall(quote)) > 1)
                          else CheckStatus.failed)
                results.append(Check(
                    name="cross_document_consistency", status=status,
                    scope="verification", citations=claim_cites[:1] + valid[:1],
                    value=value, expected=observed[0], tolerance=tol,
                    detail=(f"numbers: claim={value:g}, {group}={observed[0]:g}; "
                            f"formula: same_metric(claim) vs value in {group}, "
                            f"difference={abs(value - observed[0]):g}, tolerance={tol:g}; "
                            + ("definitions may differ; candidate for review, not an author error"
                               if status is CheckStatus.cannot_run else
                               "inconsistent across sections"))))
                discrepancy = True
                break
    return results
