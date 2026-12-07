"""Phase-1 claim placeholders.

No LLM is used. Candidate claims are selected deterministically from
statistically loaded, complete sentences. Fragments, table rows and near
duplicates are rejected; every emitted claim carries a citation that is a
literal substring of its chunk. Verdicts stay "Cannot be assessed" because no
judge runs in Phase 1, and `evaluation` says so explicitly.
"""
from __future__ import annotations

import re

from .schema import Citation, Claim, Chunk, EvaluationStatus, RubricLabel, Verdict
from .text import sentences_with_spans
from .verify_citations import quote_in_chunk

STAT_RE = re.compile(
    r"(?:\d+(?:\.\d+)?\s*%|\bp\s*[=<>]\s*0?\.\d+|\bn\s*=\s*\d+|\b(?:OR|HR|RR|AUC|CI)\b|"
    r"\b\d+(?:\.\d+)?\s*(?:mg|mmol|kg|years?|months?)\b)", re.IGNORECASE)
NUMBER_RE = re.compile(
    r"[Pp]\s*[=<>]\s*\d+(?:\.\d+)?|\d{1,3}(?:,\d{3})+(?:\.\d+)?\s*%?|\d+(?:\.\d+)?\s*%?")
METHOD_SECTION = re.compile(
    r"\b(?:methods?|protocols?|isolation|selection|clustering|annotation|"
    r"sequencing strategy|immunohistochemistry|hybridization|statistical|"
    r"quality control|data reporting|availability|online content)\b", re.IGNORECASE)
PLACEHOLDER_NOTE = ("Not evaluated: Phase 1 extracts claims deterministically and runs no "
                    "judge or reanalysis, so no verdict can be attributed.")
_STARTS_OK = re.compile(r"^[A-Z0-9\"'(\[]")
_ENDS_OK = re.compile(r"[.!?][\"')\]]?$")
_WORD_RE = re.compile(r"[a-z]{3,}")


def _numbers(text: str) -> list[str]:
    return list(dict.fromkeys(match.group(0).strip() for match in NUMBER_RE.finditer(text)))


def _is_complete(statement: str) -> bool:
    return bool(_STARTS_OK.match(statement)) and bool(_ENDS_OK.search(statement))


def _is_prose(statement: str) -> bool:
    if " | " in statement:
        return False
    alnum = [char for char in statement if char.isalnum()]
    if not alnum:
        return False
    return sum(char.isdigit() for char in alnum) / len(alnum) <= 0.20


def _tokens(text: str) -> set[str]:
    return set(_WORD_RE.findall(text.lower()))


def _near_duplicate(left: str, right: str) -> bool:
    a, b = _tokens(left), _tokens(right)
    if not a or not b:
        return False
    overlap = len(a & b) / len(a | b)
    if overlap >= 0.8:
        return True
    left_numbers, right_numbers = set(_numbers(left)), set(_numbers(right))
    return overlap >= 0.6 and bool(left_numbers) and left_numbers == right_numbers


def _candidates(chunks: list[Chunk]) -> list[tuple[float, str, Chunk, list[str], str]]:
    rows: list[tuple[float, str, Chunk, list[str], str]] = []
    for chunk in chunks:
        if chunk.kind not in {"text", "readme", "supplement"}:
            continue
        if (chunk.section or "") == "Extended Data":
            continue  # figure captions and figure panels are evidence, not claims
        if re.match(r"^(?:(?:Fig(?:ure)?|Table)\.?\s*|Extended Data (?:Fig\.?|Table)\s*)\d",
                    chunk.text.strip(), re.IGNORECASE):
            continue
        for block in re.split(r"\n\s*\n", chunk.text):
            if block.lstrip().startswith("#"):
                block = "\n".join(line for line in block.splitlines()
                                  if not line.lstrip().startswith("#"))
            for start, end in sentences_with_spans(block):
                quote = block[start:end]
                statement = re.sub(r"\s+", " ", quote).strip()
                if not 45 <= len(statement) <= 700:
                    continue
                if not _is_complete(statement) or not _is_prose(statement):
                    continue
                if re.match(r"^(?:Table|Fig(?:ure)?\.?)\s*\d", statement, re.IGNORECASE):
                    continue  # captions are evidence, not claims
                numbers = _numbers(statement)
                score = 2.0 if STAT_RE.search(statement) else 0.0
                score += min(2, len(numbers)) * 0.5
                section = chunk.section or ""
                score += 1.5 if section.lower() in {"abstract", "results", "conclusion"} else 0.0
                score -= 1.0 if METHOD_SECTION.search(section) else 0.0
                score += 1.0 if chunk.kind == "text" else 0.0  # main text before supplements
                score += 0.5 if re.search(
                    r"\b(?:associated|increased|decreased|predict|sensitivit|specificit|risk|"
                    r"difference|reduced|improved)\b", statement, re.IGNORECASE) else 0.0
                if score > 0.5:
                    rows.append((score, statement, chunk, numbers, quote))
    rows.sort(key=lambda row: row[0], reverse=True)
    return rows


def extract_placeholder_claims(chunks: list[Chunk], limit: int = 8,
                               stats: dict | None = None) -> list[Claim]:
    """Select up to `limit` complete, non-redundant claims; all are not evaluated."""
    stats = stats if stats is not None else {}
    claims: list[Claim] = []
    duplicates = 0
    rejected = 0
    for _, statement, chunk, numbers, quote in _candidates(chunks):
        if not quote_in_chunk(quote, chunk.text):
            rejected += 1
            continue
        if any(_near_duplicate(statement, claim.statement) for claim in claims):
            duplicates += 1
            continue
        claims.append(Claim(
            id=f"C{len(claims) + 1}", statement=statement, section=chunk.section,
            reported_values=numbers, source_chunk_ids=[chunk.id],
            citations=[Citation(chunk_id=chunk.id, quote=quote)],
            verdict=Verdict.cannot, rubric_label=RubricLabel.cannot,
            evaluation=EvaluationStatus.not_evaluated, confidence="low",
            reasoning=PLACEHOLDER_NOTE, notes=PLACEHOLDER_NOTE))
        if len(claims) >= limit:
            break
    if not claims:
        for chunk in chunks[:3]:
            for start, end in sentences_with_spans(chunk.text):
                quote = chunk.text[start:end]
                statement = re.sub(r"\s+", " ", quote).strip()
                if len(statement) < 40 or not _is_complete(statement):
                    continue
                claims.append(Claim(
                    id=f"C{len(claims) + 1}", statement=statement, section=chunk.section,
                    reported_values=_numbers(statement)[:6], source_chunk_ids=[chunk.id],
                    citations=[Citation(chunk_id=chunk.id, quote=quote)],
                    verdict=Verdict.cannot, rubric_label=RubricLabel.cannot,
                    evaluation=EvaluationStatus.not_evaluated, confidence="low",
                    reasoning=PLACEHOLDER_NOTE, notes=PLACEHOLDER_NOTE))
                break
            if claims:
                break
    stats.update({"claims_extracted": len(claims), "duplicates_removed": duplicates,
                  "citations_rejected": rejected})
    return claims
