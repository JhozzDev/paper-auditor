"""Parallel claim judging: BM25 evidence, strong LLM, code-verified output.

Each claim is judged in its own LLM call, so one malformed response only
affects that claim.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, field_validator

from .llm import LLM, coerce_citation_list, estimate_tokens, simplified_schema
from .retrieve import retrieve
from .schema import (Citation, Claim, Chunk, EvaluationStatus, RubricLabel, Verdict)
from .verify_citations import verify_citations

PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "judge.md"
SYSTEM_FALLBACK = "Judge the claim using only the supplied chunks; return strict JSON."


class CitationSpec(BaseModel):
    chunk_id: str
    quote: str = ""

    @field_validator("chunk_id", "quote", mode="before")
    @classmethod
    def _text(cls, value):
        return "" if value is None else str(value)


class SubFinding(BaseModel):
    text: str
    contradicted: bool = False
    citations: list[CitationSpec] = []

    @field_validator("citations", mode="before")
    @classmethod
    def _cites(cls, value):
        return coerce_citation_list(value)


class JudgementItem(BaseModel):
    id: str = ""
    verdict: Literal["Supported", "Partially supported", "Not supported", "Cannot be assessed"]
    confidence: Literal["low", "medium", "high"]
    rationale: str
    citations: list[CitationSpec] = []
    sub_findings: list[SubFinding] = []

    @field_validator("id", "rationale", mode="before")
    @classmethod
    def _text(cls, value):
        return "" if value is None else str(value)

    @field_validator("verdict", mode="before")
    @classmethod
    def _verdict(cls, value):
        raw = str(value).strip()
        for allowed in ("Supported", "Partially supported", "Not supported", "Cannot be assessed"):
            if raw.lower() == allowed.lower():
                return allowed
        return raw

    @field_validator("confidence", mode="before")
    @classmethod
    def _confidence(cls, value):
        return str(value).strip().lower()

    @field_validator("citations", mode="before")
    @classmethod
    def _cites(cls, value):
        return coerce_citation_list(value)

    @field_validator("sub_findings", mode="before")
    @classmethod
    def _subs(cls, value):
        return [value] if isinstance(value, dict) else (value or [])

    @field_validator("rationale")
    @classmethod
    def _short(cls, value):
        words = value.split()
        return " ".join(words[:80]) if len(words) > 80 else value


class JudgementBatch(BaseModel):
    claims: list[JudgementItem]

    @field_validator("claims", mode="before")
    @classmethod
    def _items(cls, value):
        return [value] if isinstance(value, dict) else (value or [])


def load_prompt() -> tuple[str, str]:
    raw = PROMPT_PATH.read_text(encoding="utf-8")
    system_part, _, user_part = raw.partition("## USER")
    return system_part.replace("## SYSTEM", "", 1).strip() or SYSTEM_FALLBACK, user_part.strip()


def _verified(citations: list[CitationSpec], by_id: dict) -> tuple[list[Citation], int]:
    valid, issues = verify_citations(
        [Citation(chunk_id=item.chunk_id, quote=item.quote) for item in citations], by_id)
    return valid, len(issues)


def _rubric(verdict: Verdict, contradicted_sub: bool, subs: list[dict]) -> RubricLabel:
    if verdict is Verdict.supported:
        return RubricLabel.verified
    if verdict is Verdict.not_supported:
        return RubricLabel.contradicted
    if verdict is Verdict.partial:
        return (RubricLabel.contradicted if contradicted_sub and
                any(sub["citations"] for sub in subs) else RubricLabel.cannot)
    return RubricLabel.cannot


def _postprocess(item: JudgementItem, by_id: dict, llm: LLM,
                 reanalyzed: bool) -> tuple[dict, int]:
    citations, rejected = _verified(item.citations, by_id)
    subs: list[dict] = []
    contradicted_sub = False
    for sub in item.sub_findings:
        valid, count = _verified(sub.citations, by_id)
        rejected += count
        if not valid:
            continue
        contradicted_sub |= sub.contradicted
        subs.append({"text": sub.text, "contradicted": sub.contradicted,
                     "citations": valid})
    verdict = Verdict(item.verdict)
    rationale = item.rationale
    if verdict in {Verdict.supported, Verdict.partial, Verdict.not_supported} and not citations:
        verdict = Verdict.cannot
        rationale = f"{rationale} [citations failed verification]".strip()
    confidence = item.confidence
    if not reanalyzed and confidence == "high":
        confidence = "medium"  # no data was recomputed in this phase
    return {
        "verdict": verdict,
        "confidence": confidence,
        "reasoning": rationale,
        "rubric_label": _rubric(verdict, contradicted_sub, subs),
        "citations": citations,
        "sub_findings": subs,
    }, rejected


async def _judge_all(claims: list[Claim], users: list[str], llm: LLM, system: str):
    async def one(claim: Claim, user: str):
        return claim.id, await llm.call_json("strong", system, user, JudgementBatch)

    return await asyncio.gather(*(one(claim, user)
                                  for claim, user in zip(claims, users)))


def judge(claims: list[Claim], chunks: list[Chunk], llm: LLM,
          top_k: int = 8, reanalyzed: bool = False) -> tuple[dict[str, dict], str]:
    """Retrieve evidence by code, judge in parallel, verify every citation by code."""
    if not claims:
        return {}, ""
    system, template = load_prompt()
    schema_json = json.dumps(simplified_schema(JudgementBatch), sort_keys=True)
    overhead = estimate_tokens(system + schema_json) + 48
    users: list[str] = []
    for claim in claims:
        context, record = retrieve(
            claim, chunks, max(100, llm.cfg.context_token_budget - overhead), top_k)
        record["call_estimate_tokens"] = estimate_tokens(
            system + template.replace("{{CLAIM}}", claim.statement)
            .replace("{{EVIDENCE}}", context) + schema_json)
        llm.context_usage.append(record)
        users.append(template.replace("{{CLAIM}}", claim.statement)
                     .replace("{{EVIDENCE}}", context))

    result: dict[str, dict] = {}
    failure = ""
    by_id = {chunk.id: chunk for chunk in chunks}
    # Each call judges exactly one claim, so take its first item whatever id the model used.
    for claim_id, (batch, reason) in asyncio.run(_judge_all(claims, users, llm, system)):
        if batch is None or not batch.claims:
            failure = failure or reason or "LLM returned no judgement"
            continue
        checked, rejected = _postprocess(batch.claims[0], by_id, llm, reanalyzed)
        llm.citation_rejects += rejected
        result[claim_id] = checked
    return result, "" if result else failure


def apply_judgements(claims: list[Claim], judgements: dict[str, dict],
                     provider: str) -> int:
    """Copy verified judgements onto claims; the dossier never trusts raw model output."""
    applied = 0
    for claim in claims:
        item = judgements.get(claim.id)
        if not item:
            continue
        claim.verdict = item["verdict"]
        claim.confidence = item["confidence"]
        claim.citations = item["citations"]
        claim.sub_findings = item.get("sub_findings", [])
        note = item["reasoning"] or "The LLM returned no reasoning."
        claim.reasoning = f"LLM judge ({provider}): {note}"
        claim.notes = claim.reasoning
        claim.rubric_label = item["rubric_label"]
        claim.sync_rubric()
        claim.evaluation = (EvaluationStatus.evaluated if claim.verdict is not Verdict.cannot
                            else EvaluationStatus.not_evaluated)
        applied += 1
    return applied