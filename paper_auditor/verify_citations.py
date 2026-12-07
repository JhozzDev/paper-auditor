"""Code-level citation verifier.

The LLM (Phase 2) may only name chunk IDs; every quote must appear in the cited
chunk after normalising case, whitespace and dash variants. Nothing is accepted
on trust. A citation whose chunk is missing is always rejected.
"""
from __future__ import annotations

import re
import unicodedata

from .schema import (Citation, Claim, EvaluationStatus, RubricLabel, Verdict,
                     rubric_for)


def normalize(text: str) -> str:
    """Normalise case, unicode, dash/quote variants and whitespace for containment."""
    text = unicodedata.normalize("NFKC", text or "").lower()
    text = (text.replace("\u2019", "'").replace("\u2018", "'")
            .replace("\u201c", '"').replace("\u201d", '"'))
    text = re.sub(r"[\u2010-\u2015\u2212]", "-", text)
    text = re.sub(r"-\s*\n\s*", "", text)
    return re.sub(r"\s+", " ", text).strip()


def quote_in_chunk(quote: str, chunk_text: str, min_len: int = 12) -> bool:
    q = normalize(quote)
    return len(q) >= min_len and q in normalize(chunk_text)


def describe_chunk(chunk) -> str:
    """Translate a verified chunk ID into a readable location. Derived from the chunk."""
    if chunk.kind in {"table", "figure"}:
        parts = []
        if chunk.page:
            parts.append(f"p. {chunk.page}")
        if chunk.section:
            parts.append(chunk.section)
        parts.append(chunk.label or chunk.kind.title())
        return ", ".join(parts)
    if chunk.kind in {"code", "supplement", "readme"}:
        file_name = chunk.file or chunk.id
        if chunk.line_start:
            end = chunk.line_end or chunk.line_start
            return f"{file_name}:L{chunk.line_start}" + (f"-{end}" if end != chunk.line_start else "")
        return file_name
    if chunk.kind == "sheet":
        sheet = chunk.meta.get("sheet", "")
        rows = chunk.meta.get("rows", "")
        prefix = f"{chunk.file or chunk.id}"
        if sheet:
            prefix += f" [{sheet}]"
        if rows:
            prefix += f", {rows} rows"
        return prefix
    if chunk.page:
        section = f", section {chunk.section}" if chunk.section else ""
        return f"p. {chunk.page}{section}"
    return chunk.section or chunk.file or chunk.id


# Backwards-compatible alias used by earlier code.
locate = describe_chunk


def verify_citation(citation: Citation, chunks_by_id: dict) -> tuple[Citation | None, str | None]:
    """Return (verified citation with derived location) or (None, rejection reason)."""
    chunk = chunks_by_id.get(citation.chunk_id)
    if chunk is None:
        return None, f"unknown chunk_id {citation.chunk_id!r}"
    if not quote_in_chunk(citation.quote, chunk.text):
        return None, f"quote not found in {citation.chunk_id!r}"
    return Citation(chunk_id=chunk.id, quote=citation.quote,
                    location=describe_chunk(chunk)), None


def verify_citations(citations: list[Citation], chunks_by_id: dict
                     ) -> tuple[list[Citation], list[str]]:
    """Validate a list, dropping invalid entries and reporting why."""
    valid: list[Citation] = []
    issues: list[str] = []
    seen: set[tuple[str, str]] = set()
    for citation in citations:
        checked, why = verify_citation(citation, chunks_by_id)
        if checked is None:
            issues.append(why or "invalid citation")
            continue
        key = (checked.chunk_id, normalize(checked.quote))
        if key not in seen:
            valid.append(checked)
            seen.add(key)
    return valid, issues


def verify_claim(claim: Claim, chunks_by_id: dict) -> tuple[Claim, list[str]]:
    """Drop invalid citations; a verdict left without evidence is downgraded."""
    claim.citations, issues = verify_citations(claim.citations, chunks_by_id)
    checked_checks = []
    for check in claim.checks:
        check.citations, check_issues = verify_citations(check.citations, chunks_by_id)
        issues.extend(f"check {check.name}: {why}" for why in check_issues)
        checked_checks.append(check)
    claim.checks = checked_checks
    if claim.verdict in {Verdict.supported, Verdict.partial, Verdict.not_supported} \
            and not claim.citations:
        claim.verdict = Verdict.cannot
        claim.rubric_label = RubricLabel.cannot
        claim.evaluation = EvaluationStatus.evaluated  # judged, then failed verification
        claim.confidence = "low"
        note = " [downgraded: no citation survived verification]"
        claim.reasoning = (claim.reasoning + note).strip()
        claim.notes = (claim.notes + note).strip()
        issues.append(f"claim {claim.id}: verdict downgraded, no verified citation")
    else:
        has_failed = any(check.status.value == "failed" for check in claim.checks)
        claim.rubric_label = rubric_for(claim.verdict, has_failed)
    claim.sync_rubric()
    return claim, issues
