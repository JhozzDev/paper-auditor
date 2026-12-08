"""Code-level citation verifier.

The LLM (Phase 2) may only name chunk IDs; every quote must appear in the cited
chunk after normalising case, whitespace and dash variants. Nothing is accepted
on trust. A citation whose chunk is missing is always rejected.

Changes vs. the previous version:
* `verify_claim` works on a deep copy; the caller's claim is never half-mutated.
* A downgrade no longer flips `evaluation` to "Evaluated": a claim keeps the
  status it had (a claim that a judge evaluated stays evaluated; a Phase-1
  placeholder stays "Not evaluated").
* `was_downgraded(issues)` replaces matching on message text in the caller.
* The rubric label is derived through the single `rubric_for` mapping.
"""
from __future__ import annotations

import re
import unicodedata

from .schema import (Citation, Claim, RubricLabel, Verdict, rubric_for)

DOWNGRADE_MARK = "verdict downgraded"


def normalize(text: str) -> str:
    """Normalise case, unicode, dash/quote variants and whitespace for containment.

    The same function is applied to the quote and to the chunk, so extraction
    artifacts present in both (e.g. 'immunother- apy') never break matching.
    """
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


def was_downgraded(issues: list[str]) -> bool:
    """True when verify_claim downgraded a verdict (avoids string matching in callers)."""
    return any(DOWNGRADE_MARK in issue for issue in issues)


def unverified_copy(claim: Claim, reason: str = "verification failed") -> tuple[Claim, list[str]]:
    """Safe fallback when verification itself crashes: keep the claim, drop every citation.

    Use as the default of the `_stage` call so an unverified citation can never survive.
    """
    safe = claim.model_copy(deep=True)
    safe.citations = []
    for check in safe.checks:
        check.citations = []
    if safe.verdict is not Verdict.cannot:
        safe.verdict = Verdict.cannot
        safe.rubric_label = RubricLabel.cannot
        safe.confidence = "low"
    return safe, [reason, f"claim {safe.id}: {DOWNGRADE_MARK}, citations dropped"]


def verify_claim(claim: Claim, chunks_by_id: dict) -> tuple[Claim, list[str]]:
    """Return a verified copy: invalid citations dropped, evidence-less verdicts downgraded."""
    claim = claim.model_copy(deep=True)
    claim.citations, issues = verify_citations(claim.citations, chunks_by_id)
    for check in claim.checks:
        check.citations, check_issues = verify_citations(check.citations, chunks_by_id)
        issues.extend(f"check {check.name}: {why}" for why in check_issues)

    judged_positive = claim.verdict in {Verdict.supported, Verdict.partial, Verdict.not_supported}
    if judged_positive and not claim.citations:
        claim.verdict = Verdict.cannot
        claim.rubric_label = RubricLabel.cannot
        claim.confidence = "low"
        note = " [downgraded: no citation survived verification]"
        claim.reasoning = (claim.reasoning + note).strip()
        claim.notes = (claim.notes + note).strip()
        issues.append(f"claim {claim.id}: {DOWNGRADE_MARK}, no verified citation")
    else:
        has_failed = any(check.status.value == "failed" for check in claim.checks)
        claim.rubric_label = rubric_for(claim.verdict, has_failed)
    claim.sync_rubric()
    return claim, issues