"""Reporting gaps: code-only fallback and an LLM assessment with verified citations."""
from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from .llm import LLM, coerce_citation_list, estimate_tokens, simplified_schema
from .schema import (Check, CheckStatus, Citation, EvaluationStatus, Gap, GapKind,
                     Recommendation, Verdict, fit_summary)
from .verify_citations import verify_citations

PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "gaps.md"
MAX_SUMMARY_WORDS = 150


NUMERICAL_CHECKS = {"percent_vs_count", "sum_parts_vs_total", "estimate_vs_ci",
                    "ci_vs_p_value", "correlation_vs_p", "regression_t_vs_p",
                    "welch_two_groups", "valid_ranges", "declared_comparison",
                    "text_vs_table", "cross_document_consistency", "data_recomputation"}
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _category_for_check(name: str) -> str:
    return "numerical_inconsistency" if name in NUMERICAL_CHECKS else "methodological"


def _category_for_missing(item: str) -> str:
    low = item.lower()
    if "code" in low or "script" in low:
        return "missing_code"
    if "data" in low or "supplement" in low:
        return "missing_supplementary"
    return "missing_information"


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


def dedupe_gaps(gaps: list[Gap]) -> list[Gap]:
    """Merge near-duplicate gaps (same kind/category, token Jaccard >= 0.8)."""
    kept: list[Gap] = []
    for gap in gaps:
        tokens = _tokens(gap.text)
        merged = False
        for other in kept:
            if other.kind is not gap.kind or other.category != gap.category:
                continue
            theirs = _tokens(other.text)
            if tokens and theirs and len(tokens & theirs) / len(tokens | theirs) >= 0.8:
                other.citations = list({(c.chunk_id, c.quote): c
                                        for c in [*other.citations, *gap.citations]}.values())
                other.claim_ids = list(dict.fromkeys([*other.claim_ids, *gap.claim_ids]))
                merged = True
                break
        if not merged:
            kept.append(gap)
    return kept


def build_gaps(data_code_checks: list[Check], missing_items: list[str],
               claims=None) -> list[Gap]:
    """Failed checks become documented problems; absences become missing information."""
    gaps: list[Gap] = []
    seen: set[str] = set()
    for check in data_code_checks:
        if check.status is not CheckStatus.failed:
            continue
        key = f"problem:{check.name}:{check.detail[:100]}"
        if key in seen:
            continue
        seen.add(key)
        gaps.append(Gap(kind=GapKind.documented, text=f"{check.name}: {check.detail}",
                        citations=check.citations[:3],
                        category=_category_for_check(check.name)))
    for item in missing_items:
        key = f"missing:{item[:100]}"
        if key in seen:
            continue
        seen.add(key)
        gaps.append(Gap(kind=GapKind.missing, text=item,
                        category=_category_for_missing(item)))
    for claim in claims or []:
        if (claim.evaluation is EvaluationStatus.evaluated
                and claim.verdict is Verdict.cannot):
            gaps.append(Gap(
                kind=GapKind.missing,
                text=f"Claim {claim.id} was evaluated but no supporting evidence was found: "
                     f"{claim.statement[:160]}",
                citations=claim.citations[:1], category="unverified_claim",
                claim_ids=[claim.id]))
    return dedupe_gaps(gaps)


_DESIGN_RE = re.compile(
    r"\b(?:randomi[sz]ed|randomly assigned|placebo|blinded|double-blind|clinical trial|"
    r"experimentally manipulated)\b", re.IGNORECASE)


def methodology_flags(claims, texts: list[str]) -> list[Gap]:
    """Causal language without any located experimental design signal -> missing info."""
    corpus = "\n".join(texts)
    if _DESIGN_RE.search(corpus):
        return []
    flags = []
    for claim in claims or []:
        if claim.claim_kind == "causal" and claim.citations:
            flags.append(Gap(
                kind=GapKind.missing,
                text=(f"Claim {claim.id} uses causal language, but no randomized/"
                      "experimental design was located in the supplied text; "
                      "the causal framing needs justification."),
                citations=claim.citations[:1], category="methodological",
                claim_ids=[claim.id]))
    return flags


def questions_for_authors(gaps: list[Gap]) -> list[str]:
    """Specific questions anchored to findings; parsing limits never become questions."""
    questions: list[str] = []
    seen: set[str] = set()
    for gap in gaps:
        if gap.category == "parsing_limitation":
            continue  # a technical limitation, not an author fault
        ids = f" (claim {', '.join(gap.claim_ids)})" if gap.claim_ids else ""
        if gap.category == "numerical_inconsistency":
            text = (f"Which reported value is correct for the inconsistency{ids} "
                    f"in: {gap.text[:180].rstrip('.')}?")
        elif gap.category == "unverified_claim":
            text = (f"What additional evidence supports{ids}: {gap.text[:180].rstrip('.')}?")
        elif gap.category == "missing_code":
            text = ("Could you provide the analysis code and software versions needed "
                    f"to reproduce the reported results{ids}?")
        elif gap.kind is GapKind.missing:
            text = f"Could the authors provide or clarify the missing item{ids}: {gap.text.rstrip('.')}?"
        else:
            text = ("Could the authors clarify the reported inconsistency"
                    f"{ids}: {gap.text.rstrip('.')}?")
        key = text.lower()[:120]
        if key not in seen:
            seen.add(key)
            questions.append(text[:500])
    return questions[:12]


def _citation_items(value):
    return coerce_citation_list(value)


class CitationSpec(BaseModel):
    chunk_id: str
    quote: str = ""

    @field_validator("chunk_id", "quote", mode="before")
    @classmethod
    def _text(cls, value):
        return "" if value is None else str(value)


class DocumentedProblem(BaseModel):
    text: str
    citations: list[CitationSpec] = Field(default_factory=list)

    @field_validator("citations", mode="before")
    @classmethod
    def _cites(cls, value):
        return _citation_items(value)


class MissingInfo(BaseModel):
    text: str


class AuthorQuestion(BaseModel):
    text: str
    citation: CitationSpec | None = None

    @field_validator("citation", mode="before")
    @classmethod
    def _cite(cls, value):
        items = _citation_items(value)
        return items[0] if items else None


class GapRecommendation(BaseModel):
    label: Literal["Accept", "Minor revision", "Major revision", "Reject"]
    confidence: Literal["low", "medium", "high"]
    justification: str
    citations: list[CitationSpec] = Field(default_factory=list)

    @field_validator("citations", mode="before")
    @classmethod
    def _cites(cls, value):
        return _citation_items(value)


class GapReport(BaseModel):
    documented_problems: list[DocumentedProblem] = Field(default_factory=list)
    missing_information: list[MissingInfo] = Field(default_factory=list)
    questions: list[AuthorQuestion] = Field(default_factory=list)
    recommendation: GapRecommendation
    summary: str = ""

    @field_validator("documented_problems", "missing_information", "questions", mode="before")
    @classmethod
    def _items(cls, value):
        return [value] if isinstance(value, dict) else (value or [])


RECOMMENDATION_LABELS = {Recommendation.accept: "Accept",
                         Recommendation.minor: "Minor revision",
                         Recommendation.major: "Major revision",
                         Recommendation.reject: "Reject"}


def _align_summary(text: str, recommendation: Recommendation) -> str:
    """The summary and the recommendation field always name the same outcome."""
    for label in RECOMMENDATION_LABELS.values():
        text = re.sub(rf"\b{re.escape(label)}\b", RECOMMENDATION_LABELS[recommendation],
                      text, flags=re.IGNORECASE)
    return text


@dataclass
class GapAssessment:
    gaps: list[Gap]
    questions: list[str]
    recommendation: Recommendation
    confidence: str
    justification: list[Citation]
    summary: str
    dropped_citations: int


def load_prompt() -> tuple[str, str]:
    raw = PROMPT_PATH.read_text(encoding="utf-8")
    system_part, _, user_part = raw.partition("## USER")
    return system_part.replace("## SYSTEM", "", 1).strip(), user_part.strip()


def _verify(citations: list[CitationSpec], chunks_by_id: dict) -> tuple[list[Citation], int]:
    valid, issues = verify_citations(
        [Citation(chunk_id=item.chunk_id, quote=item.quote) for item in citations],
        chunks_by_id)
    return valid, len(issues)


def assess_gaps(claims, checks: list[Check], inventory: dict, limitations: list[str],
                chunks: list, llm: LLM, lang: str = "en",
                stats: dict | None = None) -> GapAssessment | None:
    """LLM assessment; every returned citation is re-verified before it enters the dossier."""
    stats = stats if stats is not None else {}
    try:
        system, template = load_prompt()
        by_id = {chunk.id: chunk for chunk in chunks}
        evidence: list[dict] = []
        for source in [*claims, *checks]:
            for citation in source.citations:
                if citation.chunk_id in by_id and citation.quote not in {
                        item["quote"] for item in evidence}:
                    evidence.append({"chunk_id": citation.chunk_id, "quote": citation.quote})
        evidence = evidence[:40]
        payload = {
            "CLAIMS": [{"id": c.id, "statement": c.statement,
                        "verdict": c.verdict.value} for c in claims],
            "CHECKS": [{"name": c.name, "status": c.status.value, "detail": c.detail}
                       for c in checks],
            "INVENTORY": inventory,
            "LIMITATIONS": limitations,
            "EVIDENCE": evidence,
        }
        fills = {
            "{{LANGUAGE}}": "Spanish" if lang == "es" else "English",
            "{{SUMMARY_WORDS}}": str(MAX_SUMMARY_WORDS),
            "{{CLAIMS}}": json.dumps(payload["CLAIMS"], ensure_ascii=False),
            "{{CHECKS}}": json.dumps(payload["CHECKS"], ensure_ascii=False),
            "{{INVENTORY}}": json.dumps(inventory, ensure_ascii=False),
            "{{LIMITATIONS}}": json.dumps(limitations, ensure_ascii=False),
            "{{EVIDENCE}}": json.dumps(evidence, ensure_ascii=False),
        }
        user = template
        for key, value in fills.items():
            user = user.replace(key, value)
        schema_json = json.dumps(simplified_schema(GapReport), sort_keys=True)
        overhead = estimate_tokens(system + schema_json) + 48
        limit = max(100, llm.cfg.context_token_budget - overhead)
        user = user[:max(0, 4 * limit - 3)]
        stats["context"] = {"tokens_estimate": estimate_tokens(user + system + schema_json),
                            "budget": llm.cfg.context_token_budget,
                            "truncated": len(template) > len(user)}

        report, reason = asyncio.run(llm.call_json("strong", system, user, GapReport))
        if report is None:
            stats["error"] = reason
            return None
        if len(report.summary.split()) > MAX_SUMMARY_WORDS:
            repaired, repair_reason = asyncio.run(llm.call_json(
                "strong", system,
                user + f"\n\nThe summary exceeded {MAX_SUMMARY_WORDS} words. Return the same "
                       "report with a shorter summary.", GapReport))
            if repaired is not None and len(repaired.summary.split()) <= MAX_SUMMARY_WORDS:
                report = repaired
            else:
                stats["summary_repair"] = repair_reason or "still too long"
                report.summary = fit_summary(report.summary)
        stats["summary_words"] = len(report.summary.split())
    except Exception as exc:
        stats["error"] = f"{type(exc).__name__}: {exc}"
        return None

    dropped = 0
    gaps: list[Gap] = []
    for problem in report.documented_problems:
        verified, rejected = _verify(problem.citations, by_id)
        dropped += rejected
        if not verified:
            continue
        gaps.append(Gap(kind=GapKind.documented, text=problem.text, citations=verified,
                        category=("numerical_inconsistency" if re.search(
                            r"\d|inconsist|differ|mismatch|contradict", problem.text, re.I)
                            else "methodological")))
    for item in report.missing_information:
        gaps.append(Gap(kind=GapKind.missing, text=item.text,
                        category=_category_for_missing(item.text)))
    if not any(gap.kind is GapKind.missing and gap.text == item
               for gap in gaps for item in inventory.get("missing") or []):
        gaps.extend(Gap(kind=GapKind.missing, text=item,
                        category=_category_for_missing(item))
                    for item in inventory.get("missing") or [])
    gaps = dedupe_gaps(gaps)

    questions: list[str] = []
    for question in report.questions:
        verified, rejected = _verify([question.citation] if question.citation else [], by_id)
        dropped += rejected
        questions.append(question.text if not verified else
                         f"{question.text} ({verified[0].chunk_id})")
    questions = list(dict.fromkeys(questions))[:12]

    recommendation_map = {"Accept": Recommendation.accept,
                          "Minor revision": Recommendation.minor,
                          "Major revision": Recommendation.major,
                          "Reject": Recommendation.reject}
    recommendation = recommendation_map[report.recommendation.label]
    confidence = report.recommendation.confidence
    justification, rejected = _verify(report.recommendation.citations, by_id)
    dropped += rejected
    reanalyzed = any(claim.reanalyzed for claim in claims)
    weak = sum(1 for claim in claims if claim.verdict is Verdict.cannot
               or claim.evaluation is not EvaluationStatus.evaluated)
    all_supported = bool(claims) and all(claim.verdict is Verdict.supported for claim in claims)
    if not reanalyzed and confidence == "high":
        confidence = "medium"
    if all_supported and not reanalyzed:
        confidence = "medium" if confidence == "high" else confidence
        if recommendation is Recommendation.accept and not justification:
            recommendation = Recommendation.minor
    if weak * 2 > len(claims):
        confidence = "low"
    if recommendation in {Recommendation.accept, Recommendation.reject} and not justification:
        recommendation, confidence = Recommendation.major, "medium"
    elif confidence == "high" and not justification:
        confidence = "medium"
    # Missing files alone never justify Major/Reject: without a documented
    # problem or a contradicted claim, severity caps at Minor revision.
    contradicted_claim = any(
        claim.verdict is Verdict.not_supported
        or any(sub.get("contradicted") for sub in claim.sub_findings) for claim in claims)
    if (recommendation in {Recommendation.major, Recommendation.reject}
            and justification
            and not any(gap.kind is GapKind.documented for gap in gaps)
            and not contradicted_claim):
        recommendation, confidence = Recommendation.minor, "medium"
    stats["dropped_citations"] = dropped
    stats["confidence"] = confidence
    return GapAssessment(gaps, questions, recommendation, confidence, justification,
                         _align_summary(report.summary, recommendation), dropped)