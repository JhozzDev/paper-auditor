"""Claim extraction: deterministic Phase-1 placeholders or LLM-selected claims.

The LLM path is bounded to central sections, verifies every citation by code and
falls back to the deterministic extractor on any failure.

Deterministic fallback details (Phase 1): candidate claims are selected from
statistically loaded, complete sentences. Fragments, table rows and near
duplicates are rejected; every emitted claim carries a citation that is a
literal substring of its chunk. Verdicts stay "Cannot be assessed" because no
judge runs in Phase 1, and `evaluation` says so explicitly.

Changes in this version (on top of the section/page spread and background cap):
* Non-claims are dropped: e-mails, postal addresses, "reprint requests",
  funding/disclosure lines, and URLs that carry no statistic.
* Limitations and speculation ("we did not study...", "it is possible that...",
  "may underlie...") never take a claim slot.
* Vague sentences (no number, no statistic, no result verb) are dropped.
* Superscript references ("diabetes.5 Despite", "alone.18,19") now split
  sentences that the generic splitter glued together. The quote stays a literal
  substring of the chunk (the reference digits are simply left out of it), and
  the sentence is remembered as "cited" so it can be tagged `background`.
* `reported_values` ignores superscript references, "Fig. 1 and 2" sequences and
  "type 1/2".
* Skipped sentences are counted in `stats["skipped"]` by reason.
"""
from __future__ import annotations

import asyncio
import json
import math
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from .llm import LLM, estimate_tokens, simplified_schema
from .schema import (Citation, Claim, Chunk, EvaluationStatus, ReportedValue,
                     RubricLabel, Verdict)
from .text import sentences_with_spans
from .verify_citations import quote_in_chunk

STAT_RE = re.compile(
    r"(?:\d+(?:\.\d+)?\s*%|\bp\s*[=<>]\s*0?\.\d+|\bn\s*=\s*\d+|\b(?:OR|HR|RR|AUC|CI)\b|"
    r"\b\d+(?:\.\d+)?\s*(?:mg|mmol|kg|years?|months?)\b)", re.IGNORECASE)
NUMBER_RE = re.compile(
    r"[Pp]\s*[=<>]\s*\d+(?:\.\d+)?|\d{1,3}(?:,\d{3})+(?:\.\d+)?\s*%?|\d+(?:\.\d+)?\s*%?")

# A superscript reference list glued to the preceding word: "diabetes.5", "alone.18,19".
_SUP_CITE = r"\d{1,3}(?:[,\u2013\-]\d{1,3})*"
_SUP_RE = re.compile(r"(?<=[A-Za-z])[.,;:]" + _SUP_CITE + r"(?=\s|$)")
_SUP_BOUNDARY = re.compile(
    r"(?<=[A-Za-z\)])([.!?])" + _SUP_CITE + r"(?=\s+[A-Z(\[]|\s*$)")

# Things that look like numbers but are not reported values.
_REF_RE = re.compile(
    r"\(\s*\d+(?:\s*[\u2013\u2014\-,]\s*\d+)*\s*\)"                       # (2-4), (23)
    r"|\b(?:Figs?|Figures?|Tables?)\.?\s*S?\d+[A-Za-z]?"                  # Fig. 1, table S2
    r"(?:\s*(?:,|and|&|[\u2013\-])\s*S?\d+[A-Za-z]?)*"                    # ... and 2, 3-4
    r"|\btype\s*[12]\b", re.IGNORECASE)                                   # type 2 diabetes

METHOD_SECTION = re.compile(
    r"\b(?:methods?|protocols?|isolation|selection|clustering|annotation|"
    r"sequencing strategy|immunohistochemistry|hybridization|statistical|"
    r"quality control|data reporting|availability|online content)\b", re.IGNORECASE)
GENERIC_SECTIONS = {"", "front matter", "body", "unknown"}
STRONG_SECTIONS = ("abstract", "results", "conclusion")
BACKGROUND_RE = re.compile(
    r"\(\s*\d+(?:\s*[\u2013\u2014\-,]\s*\d+)*\s*\)"
    r"|\b(?:it takes|can be cured|has been shown|have been shown|"
    r"previously (?:been )?(?:shown|reported|described)|is (?:widely )?(?:known|thought|believed))\b",
    re.IGNORECASE)
RESULT_MARK_RE = re.compile(
    r"\b(?:we|our|ours|in this study|this (?:panel|test|study|analysis|approach|assay)|"
    r"in practice)\b", re.IGNORECASE)
CLAIM_VERB_RE = re.compile(
    r"\b(?:associated|increas\w*|decreas\w*|predict\w*|sensitiv\w*|specific\w*|risk|"
    r"differ\w*|reduc\w*|improv\w*|discriminat\w*|reclassif\w*|significan\w*|higher|"
    r"lower|greater|outperform\w*|correlat\w*)\b", re.IGNORECASE)

# Not scientific claims: contact data, funding, disclosures.
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_URL_RE = re.compile(r"(?:https?://|\bwww\.\s?)\S+", re.IGNORECASE)
_ADMIN_RE = re.compile(
    r"\b(?:reprint requests?|correspondence|supported by|funded by|grants? (?:from|no)|"
    r"conflicts? of interest|disclosure forms?|copyright|all rights reserved|"
    r"received (?:for publication|from)|accepted for publication)\b|\u00a9", re.IGNORECASE)
_ADDRESS_RE = re.compile(
    r"\b\d+\s+[A-Z][\w.]*\s+(?:St|Street|Ave|Avenue|Rd|Road|Blvd|Dr)\b\.?")
_ADMIN_START_RE = re.compile(r"^(?:From the|Address|Supported by|Presented at|Drs?\.)",
                             re.IGNORECASE)
# Limitations, speculation and open questions: useful for reporting gaps, not claims.
_LIMITATION_RE = re.compile(
    r"\b(?:we did not (?:study|examine|assess|evaluate|measure|include|investigate)|"
    r"did not (?:allow|permit)|(?:it is|it was) possible that|could (?:improve|explain)|"
    r"may underlie|limitations? (?:of|include)|should be interpreted|"
    r"(?:further|future) (?:studies|research|work)|remains? (?:to be|an untested)|"
    r"untested hypothesis)\b", re.IGNORECASE)

PLACEHOLDER_NOTE = ("Not evaluated: Phase 1 extracts claims deterministically and runs no "
                    "judge or reanalysis, so no verdict can be attributed.")
_STARTS_OK = re.compile(r"^[A-Z0-9\"'(\[]")
_ENDS_OK = re.compile(r"[.!?][\"')\]]?$")
_WORD_RE = re.compile(r"[a-z]{3,}")


def _numbers(text: str) -> list[str]:
    cleaned = _SUP_RE.sub(" ", _REF_RE.sub(" ", text))
    return list(dict.fromkeys(match.group(0).strip() for match in NUMBER_RE.finditer(cleaned)))


def _is_complete(statement: str) -> bool:
    return bool(_STARTS_OK.match(statement)) and bool(_ENDS_OK.search(statement))


def _is_prose(statement: str) -> bool:
    if " | " in statement:
        return False
    alnum = [char for char in statement if char.isalnum()]
    if not alnum:
        return False
    return sum(char.isdigit() for char in alnum) / len(alnum) <= 0.20


def _is_noise(statement: str) -> bool:
    """Contact lines, funding, disclosures. A URL alone is noise only without a statistic."""
    if (_EMAIL_RE.search(statement) or _ADMIN_RE.search(statement)
            or _ADDRESS_RE.search(statement) or _ADMIN_START_RE.match(statement)):
        return True
    return bool(_URL_RE.search(statement)) and not STAT_RE.search(statement)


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


def _split_on_superscripts(block: str, start: int, end: int):
    """Split a sentence span at superscript references ("...diabetes.5 Despite ...").

    Yields (start, end, cited) offsets into `block`. The reference digits are left out
    of the span, so every quote is still a literal substring of the chunk.
    """
    segment = block[start:end]
    pieces: list[tuple[int, int, bool]] = []
    last = 0
    for match in _SUP_BOUNDARY.finditer(segment):
        pieces.append((last, match.start() + 1, True))   # keep the period, drop the digits
        last = match.end()
    if last < len(segment):
        pieces.append((last, len(segment), False))
    for a, b, cited in pieces:
        text = segment[a:b]
        lead = len(text) - len(text.lstrip())
        tail = len(text) - len(text.rstrip())
        if (b - tail) - (a + lead) > 0:
            yield start + a + lead, start + b - tail, cited


def _section_bonus(section: str) -> float:
    name = section.strip().lower()
    if name in GENERIC_SECTIONS:
        return 0.0
    if name.startswith(STRONG_SECTIONS):
        return 1.5
    if name.startswith("discussion"):
        return 0.5
    return 0.0


def _claim_type(statement: str, section: str, cited: bool = False) -> str:
    if METHOD_SECTION.search(section):
        return "method"
    if RESULT_MARK_RE.search(statement):
        return "result"
    strong = section.strip().lower().startswith(STRONG_SECTIONS)
    if BACKGROUND_RE.search(statement) or (cited and not strong):
        return "background"
    return "result" if strong else "unknown"


def _bucket(chunk: Chunk) -> str:
    """Spread key: the section when it is a real one, otherwise the page."""
    # "Abstract: Results" and "Abstract: Methods" share one bucket ("abstract").
    section = (chunk.section or "").strip().lower().split(":")[0].strip()
    if section in GENERIC_SECTIONS:
        return f"page:{chunk.page or 0}"
    return f"section:{section}"


Row = tuple[float, str, Chunk, list[str], str, str]


def _candidates(chunks: list[Chunk], skipped: dict[str, int] | None = None) -> list[Row]:
    skipped = skipped if skipped is not None else {}

    def skip(reason: str) -> None:
        skipped[reason] = skipped.get(reason, 0) + 1

    rows: list[Row] = []
    for chunk in chunks:
        if chunk.kind not in {"text", "readme", "supplement"}:
            continue
        if (chunk.section or "") == "Extended Data":
            continue  # figure captions and figure panels are evidence, not claims
        if re.match(r"^(?:(?:Fig(?:ure)?|Table)\.?\s*|Extended Data (?:Fig\.?|Table)\s*)\d",
                    chunk.text.strip(), re.IGNORECASE):
            continue
        section = chunk.section or ""
        for block in re.split(r"\n\s*\n", chunk.text):
            if block.lstrip().startswith("#"):
                block = "\n".join(line for line in block.splitlines()
                                  if not line.lstrip().startswith("#"))
            for sent_start, sent_end in sentences_with_spans(block):
                for start, end, cited in _split_on_superscripts(block, sent_start, sent_end):
                    quote = block[start:end]
                    statement = re.sub(r"\s+", " ", quote).strip()
                    if not 45 <= len(statement) <= 700:
                        continue
                    if not _is_complete(statement) or not _is_prose(statement):
                        continue
                    if re.match(r"^(?:Table|Fig(?:ure)?\.?)\s*\d", statement, re.IGNORECASE):
                        continue  # captions are evidence, not claims
                    if _is_noise(statement):
                        skip("noise")
                        continue
                    if _LIMITATION_RE.search(statement):
                        skip("limitation")
                        continue
                    numbers = _numbers(statement)
                    if not (numbers or STAT_RE.search(statement)
                            or CLAIM_VERB_RE.search(statement)):
                        skip("vague")
                        continue
                    ctype = _claim_type(statement, section, cited)
                    score = 2.0 if STAT_RE.search(statement) else 0.0
                    score += min(2, len(numbers)) * 0.5
                    score += _section_bonus(section)
                    score -= 1.0 if METHOD_SECTION.search(section) else 0.0
                    score -= 2.0 if ctype == "background" else 0.0
                    score += 1.0 if chunk.kind == "text" else 0.0  # main text before supplements
                    score += 0.5 if CLAIM_VERB_RE.search(statement) else 0.0
                    if score > 0.5:
                        rows.append((score, statement, chunk, numbers, quote, ctype))
    rows.sort(key=lambda row: row[0], reverse=True)
    return rows


def _classify_kind(statement: str, section: str = "") -> str:
    """Methodology kind from textual signals; later stages may gate checks on it."""
    low = statement.lower()
    if re.search(r"\b(?:no|not|without|failed to)\b[^.]{0,40}\b(?:significant|associated|"
                 r"difference|effect|improvement)\b", low):
        return "negative"
    if re.search(r"\b(?:predict\w*|prognostic|forecast\w*|classifier|discriminat\w*)\b", low):
        return "predictive"
    if re.search(r"\b(?:caus\w*|led to|effect of|randomi[sz]ed|intervention)\b", low):
        return "causal"
    if re.search(r"\b(?:compar\w*|versus|vs\.?|higher than|lower than|outperform\w*)\b", low):
        return "comparative"
    if re.search(r"\b(?:associat\w*|correlat\w*|linked to|related to)\b", low):
        return "association"
    if METHOD_SECTION.search(section):
        return "methodological"
    if re.search(r"\b(?:prevalence|proportion|characteristics|median|mean)\b", low):
        return "descriptive"
    return "other"


def _make_claim(index: int, statement: str, chunk: Chunk, numbers: list[str],
                quote: str, ctype: str) -> Claim:
    return Claim(
        id=f"C{index}", statement=statement, section=chunk.section, claim_type=ctype,
        claim_kind=_classify_kind(statement, chunk.section or ""),
        reported_values=numbers, source_chunk_ids=[chunk.id],
        citations=[Citation(chunk_id=chunk.id, quote=quote)],
        verdict=Verdict.cannot, rubric_label=RubricLabel.cannot,
        evaluation=EvaluationStatus.not_evaluated, confidence="low",
        reasoning=PLACEHOLDER_NOTE, notes=PLACEHOLDER_NOTE)


def extract_placeholder_claims(chunks: list[Chunk], limit: int = 8,
                               stats: dict | None = None) -> list[Claim]:
    """Select up to `limit` complete, non-redundant, well-spread claims (not evaluated)."""
    stats = stats if stats is not None else {}
    skipped: dict[str, int] = {}
    rows = _candidates(chunks, skipped)
    bucket_cap = max(2, math.ceil(limit / 3))
    background_cap = max(1, limit // 4)

    chosen: list[Row] = []
    taken: set[int] = set()
    dead: set[int] = set()      # rejected or duplicate: never retried in the second pass
    per_bucket: dict[str, int] = {}
    background = 0
    duplicates = 0
    rejected = 0

    for enforce_bucket_cap in (True, False):
        for i, row in enumerate(rows):
            if len(chosen) >= limit:
                break
            if i in taken or i in dead:
                continue
            _, statement, chunk, _, quote, ctype = row
            bucket = _bucket(chunk)
            if enforce_bucket_cap and per_bucket.get(bucket, 0) >= bucket_cap:
                continue
            if ctype == "background" and background >= background_cap:
                continue
            if not quote_in_chunk(quote, chunk.text):
                rejected += 1
                dead.add(i)
                continue
            if any(_near_duplicate(statement, other[1]) for other in chosen):
                duplicates += 1
                dead.add(i)
                continue
            chosen.append(row)
            taken.add(i)
            per_bucket[bucket] = per_bucket.get(bucket, 0) + 1
            background += ctype == "background"

    # Present in document order so claim ids follow the paper.
    order = {chunk.id: position for position, chunk in enumerate(chunks)}
    chosen.sort(key=lambda row: (order.get(row[2].id, 0), -row[0]))
    claims = [_make_claim(n, statement, chunk, numbers, quote, ctype)
              for n, (_, statement, chunk, numbers, quote, ctype) in enumerate(chosen, 1)]

    if not claims:
        pool = sorted((chunk for chunk in chunks if chunk.kind in {"text", "readme", "supplement"}),
                      key=lambda chunk: len(chunk.text), reverse=True)[:5]
        for chunk in pool:
            for start, end in sentences_with_spans(chunk.text):
                quote = chunk.text[start:end]
                statement = re.sub(r"\s+", " ", quote).strip()
                if len(statement) < 40 or not _is_complete(statement) or _is_noise(statement):
                    continue
                if not quote_in_chunk(quote, chunk.text):
                    continue
                claims.append(_make_claim(len(claims) + 1, statement, chunk,
                                          _numbers(statement)[:6], quote, "unknown"))
                break
            if len(claims) >= 3:
                break

    by_type: dict[str, int] = {}
    for claim in claims:
        by_type[claim.claim_type] = by_type.get(claim.claim_type, 0) + 1
    stats.update({"claims_extracted": len(claims), "duplicates_removed": duplicates,
                  "citations_rejected": rejected, "by_type": by_type,
                  "buckets": dict(per_bucket), "skipped": skipped})
    return claims


PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "claims.md"
CENTRAL_SECTIONS = ("abstract", "conclusion", "results", "introduction", "discussion",
                    "background")
TABLE_KINDS = {"table", "figure"}
VALUE_ROLES = Literal["estimate", "ci_low", "ci_high", "p_value", "n", "percent",
                      "mean", "sd", "se", "other"]
CLAIM_TYPES = Literal["effect", "association", "performance", "descriptive",
                      "methodological", "causal", "comparative", "predictive",
                      "negative", "other"]


class ClaimValue(BaseModel):
    role: VALUE_ROLES = "other"
    value: str
    unit: str = ""
    context: str = ""
    comparator: str = ""

    @field_validator("value", "unit", "context", "comparator", mode="before")
    @classmethod
    def _text(cls, value):
        return "" if value is None else str(value)


class LLMClaim(BaseModel):
    id: str
    text: str = Field(min_length=20, max_length=400)
    type: CLAIM_TYPES
    source_chunk_ids: list[str] = Field(min_length=1)
    quote: str = Field(min_length=12)
    reported_values: list[ClaimValue] = Field(default_factory=list)

    @staticmethod
    def _as_list(value):
        """Some providers serialise arrays as JSON strings; accept both shapes."""
        if isinstance(value, str):
            try:
                return json.loads(value)
            except ValueError:
                return [value]
        if isinstance(value, dict):
            return [value]
        return value or []

    @field_validator("source_chunk_ids", mode="before")
    @classmethod
    def _ids(cls, value):
        return cls._as_list(value)

    @field_validator("reported_values", mode="before")
    @classmethod
    def _values(cls, value):
        return cls._as_list(value)

    @field_validator("text", mode="before")
    @classmethod
    def _statement(cls, value):
        return str(value)

    @field_validator("quote", mode="before")
    @classmethod
    def _quotation(cls, value):
        if isinstance(value, (list, tuple)):
            return str(value[0]) if value else ""
        return str(value)

    @field_validator("type", mode="before")
    @classmethod
    def _type(cls, value):
        names = {"efecto": "effect", "asociación": "association", "asociacion": "association",
                 "rendimiento": "performance", "descriptivo": "descriptive",
                 "metodológico": "methodological", "metodologico": "methodological",
                 "otro": "other"}
        return names.get(str(value).strip().lower(), str(value).strip().lower())

    @field_validator("quote")
    @classmethod
    def _quote_length(cls, value: str) -> str:
        words = value.split()
        return " ".join(words[:40]) if len(words) > 40 else value


class LLMClaims(BaseModel):
    claims: list[LLMClaim] = Field(min_length=3, max_length=8)


def load_prompt() -> tuple[str, str]:
    raw = PROMPT_PATH.read_text(encoding="utf-8")
    system_part, _, user_part = raw.partition("## USER")
    return system_part.replace("## SYSTEM", "", 1).strip(), user_part.strip()


def _rank(chunk: Chunk) -> int:
    section = (chunk.section or "").lower()
    for index, name in enumerate(CENTRAL_SECTIONS):
        if name in section:
            return index
    return 5 if chunk.kind in TABLE_KINDS else 99


def build_claims_context(chunks: list[Chunk], budget: int,
                         system: str, schema_json: str) -> tuple[str, dict]:
    """Only central sections/captions, ordered by importance, under `budget`."""
    overhead = estimate_tokens(system + schema_json) + 96
    available = max(1, budget - overhead)
    ranked = sorted(chunks, key=_rank)
    selected = [chunk for chunk in ranked if _rank(chunk) < 99][:30]
    parts: list[str] = []
    used = 0
    truncated: list[str] = []
    omitted: list[str] = []
    for chunk in selected:
        room = available - used
        if room < 8:
            omitted.append(chunk.id)
            continue
        text = chunk.text
        if estimate_tokens(text) > room:
            limit = max(0, 4 * room - 3)
            text = text[:limit]
            truncated.append(chunk.id)
        used += estimate_tokens(text)
        parts.append(f"[{chunk.id}] (section: {chunk.section or 'unknown'}, "
                     f"kind: {chunk.kind})\n{text}")
    report = {"budget": budget, "tokens": used + overhead,
              "included": [chunk.id for chunk in selected
                           if chunk.id not in omitted],
              "truncated": truncated, "omitted": omitted}
    return "\n\n".join(parts), report


def extract_claims(chunks: list[Chunk], llm: LLM, limit: int = 8,
                   stats: dict | None = None) -> list[Claim]:
    """LLM-picked central claims, code-verified; deterministic fallback on failure."""
    stats = stats if stats is not None else {}
    try:
        system, template = load_prompt()
        schema_json = json.dumps(simplified_schema(LLMClaims), sort_keys=True)
        context, report = build_claims_context(
            chunks, llm.cfg.context_token_budget, system, schema_json)
        stats["context"] = report
        llm.context_usage.append({"claim_id": "claims_extraction",
                                  "context_tokens": report["tokens"],
                                  "budget": report["budget"],
                                  "call_estimate_tokens": report["tokens"],
                                  "truncated_chunks": len(report["truncated"]),
                                  "omitted": report["omitted"]})
        batch, reason = asyncio.run(llm.call_json(
            "fast", system, template.replace("{{CHUNKS}}", context), LLMClaims))
    except Exception as exc:
        batch, reason = None, f"claims LLM stage failed: {type(exc).__name__}: {exc}"
    if batch is None:
        stats["llm_claims_error"] = reason
        return extract_placeholder_claims(chunks, limit, stats=stats)

    by_id = {chunk.id: chunk for chunk in chunks}
    claims: list[Claim] = []
    dropped: list[dict] = []
    for item in batch.claims[:limit]:
        valid = [cid for cid in item.source_chunk_ids if cid in by_id]
        if not valid:
            dropped.append({"id": item.id, "reason": "unknown chunk_id",
                            "chunk_ids": item.source_chunk_ids})
            continue
        hit = next((cid for cid in valid if quote_in_chunk(item.quote, by_id[cid].text)), None)
        if hit is None:
            dropped.append({"id": item.id, "reason": "quote not found",
                            "chunk_ids": valid})
            continue
        values = [ReportedValue(role=value.role, value=value.value, unit=value.unit,
                                context=value.context, comparator=value.comparator)
                  for value in item.reported_values]
        # The dossier schema uses coarse claim types; keep the model's finer type in claim_kind.
        coarse = {"effect": "result", "association": "result", "performance": "result",
                  "descriptive": "background", "methodological": "method",
                  "causal": "result", "comparative": "result", "predictive": "result",
                  "negative": "result", "other": "unknown"}[item.type]
        claims.append(Claim(
            id=f"C{len(claims) + 1}", statement=item.text, section=by_id[hit].section,
            claim_type=coarse, claim_kind=item.type,
            reported_values=[value.value for value in values],
            values=values, source_chunk_ids=[hit],
            citations=[Citation(chunk_id=hit, quote=item.quote)],
            verdict=Verdict.cannot, rubric_label=RubricLabel.cannot,
            evaluation=EvaluationStatus.not_evaluated, confidence="low",
            reasoning=PLACEHOLDER_NOTE, notes=PLACEHOLDER_NOTE))
    by_type: dict[str, int] = {}
    for claim in claims:
        by_type[claim.claim_type] = by_type.get(claim.claim_type, 0) + 1
    stats.update({"claims_extracted": len(claims), "claims_dropped": dropped,
                  "by_type": by_type})
    if not claims:
        stats["llm_claims_error"] = "all LLM claims failed citation verification"
        return extract_placeholder_claims(chunks, limit, stats=stats)
    return claims