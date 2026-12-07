"""Phase-1 claim placeholders.

No LLM is used. Candidate claims are selected deterministically from
statistically loaded sentences, but every verdict stays "Cannot be assessed"
because Phase 1 does not judge evidence.
"""
from __future__ import annotations

import re

from .schema import Citation, Claim, Chunk, RubricLabel, Verdict

STAT_RE = re.compile(
    r"(?:\d+(?:\.\d+)?\s*%|\bp\s*[=<>]\s*0?\.\d+|\bn\s*=\s*\d+|\b(?:OR|HR|RR|AUC|CI)\b|"
    r"\b\d+(?:\.\d+)?\s*(?:mg|mmol|kg|years?|months?)\b)", re.IGNORECASE)
NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")
PLACEHOLDER_NOTE = ("Phase 1 placeholder: claim extracted deterministically; no LLM judge or "
                    "reanalysis was run, so the claim cannot be assessed.")


def _candidates(chunks: list[Chunk]) -> list[tuple[float, str, Chunk, list[str]]]:
    rows: list[tuple[float, str, Chunk, list[str]]] = []
    for chunk in chunks:
        if chunk.kind not in {"text", "readme", "supplement"}:
            continue
        for sentence in re.split(r"(?<=[.!?])\s+", chunk.text):
            statement = re.sub(r"\s+", " ", sentence).strip()
            if not 45 <= len(statement) <= 700:
                continue
            if re.match(r"^(?:Table|Fig(?:ure)?\.?)\s*\d", statement, re.IGNORECASE):
                continue  # captions are evidence, not claims
            numbers = NUMBER_RE.findall(statement)
            score = 2.0 if STAT_RE.search(statement) else 0.0
            score += min(2, len(numbers)) * 0.5
            section = (chunk.section or "").lower()
            score += 1.5 if section in {"abstract", "results", "conclusion"} else 0.0
            score += 0.5 if re.search(
                r"\b(?:associated|increased|decreased|predict|sensitivit|specificit|risk|"
                r"difference|reduced|improved)\b", statement, re.IGNORECASE) else 0.0
            if score > 0.5:
                rows.append((score, statement, chunk, numbers[:8]))
    rows.sort(key=lambda row: row[0], reverse=True)
    return rows


def extract_placeholder_claims(chunks: list[Chunk], limit: int = 8) -> list[Claim]:
    """Select up to `limit` candidate claims; all remain Cannot be assessed."""
    claims: list[Claim] = []
    seen: set[str] = set()
    for _, statement, chunk, numbers in _candidates(chunks):
        key = statement.lower()[:160]
        if key in seen:
            continue
        seen.add(key)
        claims.append(Claim(
            id=f"C{len(claims) + 1}", statement=statement, reported_values=numbers,
            source_chunk_ids=[chunk.id],
            citations=[Citation(chunk_id=chunk.id, quote=statement)],
            verdict=Verdict.cannot, rubric_label=RubricLabel.cannot, confidence="low",
            reasoning=PLACEHOLDER_NOTE, notes=PLACEHOLDER_NOTE))
        if len(claims) >= limit:
            break
    if not claims:
        for chunk in chunks[:3]:
            text = re.sub(r"\s+", " ", chunk.text).strip()
            if len(text) < 40:
                continue
            statement = text[:600]
            claims.append(Claim(
                id=f"C{len(claims) + 1}", statement=statement,
                reported_values=NUMBER_RE.findall(text)[:6],
                source_chunk_ids=[chunk.id],
                citations=[Citation(chunk_id=chunk.id, quote=statement)],
                verdict=Verdict.cannot, rubric_label=RubricLabel.cannot, confidence="low",
                reasoning=PLACEHOLDER_NOTE, notes=PLACEHOLDER_NOTE))
    return claims
