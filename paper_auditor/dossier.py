"""Assemble a schema-valid dossier and render the seven required Markdown sections."""
from __future__ import annotations

import json
import re
from pathlib import Path

from .schema import (Check, CheckStatus, Citation, Claim, Dossier, EvaluationStatus, Gap,
                     GapKind, Recommendation, Verdict, fit_summary)


def _counts(claims: list[Claim]) -> dict[str, int]:
    return {verdict.value: sum(1 for claim in claims if claim.verdict is verdict)
            for verdict in Verdict}


def _summary(title: str, claims: list[Claim], checks: list[Check],
             recommendation: Recommendation, confidence: str, lang: str) -> str:
    counts = _counts(claims)
    passed = sum(1 for check in checks if check.status is CheckStatus.passed)
    failed = sum(1 for check in checks if check.status is CheckStatus.failed)
    not_evaluated = sum(1 for claim in claims
                        if claim.evaluation is EvaluationStatus.not_evaluated)
    if lang == "es":
        text = (f"Auditoría de «{title}». {len(claims)} afirmaciones principales: "
                f"{counts['Supported']} respaldadas, {counts['Partially supported']} parcialmente "
                f"respaldadas, {counts['Not supported']} contradichas y "
                f"{counts['Cannot be assessed']} no evaluables; "
                f"{not_evaluated} no fueron evaluadas. "
                f"Comprobaciones de datos y código: {passed} correctas y {failed} fallidas. "
                f"Recomendación: {recommendation.value} (confianza {confidence}).")
    else:
        text = (f"Audit of \"{title}\". {len(claims)} main claims: {counts['Supported']} supported, "
                f"{counts['Partially supported']} partially supported, "
                f"{counts['Not supported']} not supported, and "
                f"{counts['Cannot be assessed']} cannot be assessed; "
                f"{not_evaluated} were not evaluated. "
                f"Data and code checks: {passed} passed, {failed} failed. "
                f"Recommendation: {recommendation.value} (confidence: {confidence}).")
    return fit_summary(text)


def decide_recommendation(claims: list[Claim]) -> tuple[Recommendation, str]:
    """Conservative decision; absent evidence never yields acceptance."""
    if not claims:
        return Recommendation.major, "low"
    total = len(claims)
    counts = _counts(claims)
    contradicted = counts["Not supported"]
    supported = counts["Supported"]
    partial = counts["Partially supported"]
    if contradicted >= max(1, total / 2):
        return Recommendation.reject, "low"
    if contradicted:
        return Recommendation.major, "medium"
    if supported == total:
        return Recommendation.accept, "medium"
    if supported + partial >= total / 2:
        return Recommendation.minor, "low"
    return Recommendation.major, "low"


def _justification(claims: list[Claim], checks: list[Check],
                   gaps: list[Gap]) -> list[Citation]:
    ordered = sorted(claims, key=lambda claim: {
        Verdict.not_supported: 0, Verdict.supported: 1, Verdict.partial: 2,
        Verdict.cannot: 3}.get(claim.verdict, 4))
    citations: list[Citation] = []
    for claim in ordered:
        if claim.verdict is Verdict.cannot:
            continue
        citations.extend(claim.citations)
        if len(citations) >= 3:
            return citations[:3]
    for check in checks:
        if check.status is CheckStatus.failed:
            citations.extend(check.citations)
    for gap in gaps:
        if gap.kind is GapKind.documented:
            citations.extend(gap.citations)
    return citations[:3]


def _align_summary(summary: str, recommendation: Recommendation) -> str:
    for label in ("Accept", "Minor revision", "Major revision", "Reject",
                  "Not determined: no claim was assessed"):
        summary = re.sub(rf"\b{re.escape(label)}\b", recommendation.value, summary,
                         flags=re.IGNORECASE)
    return summary


def assemble_dossier(paper_id: str, title: str, claims: list[Claim],
                     data_code_checks: list[Check], gaps: list[Gap],
                     questions: list[str], lang: str = "en",
                     identifiers: list[str] | None = None,
                     metadata: dict | None = None,
                     limitations: list[str] | None = None,
                     summary: str | None = None,
                     recommendation: Recommendation | None = None,
                     confidence: str | None = None,
                     justification: list[Citation] | None = None) -> Dossier:
    auto_recommendation, auto_confidence = decide_recommendation(claims)
    recommendation = recommendation or auto_recommendation
    confidence = confidence or auto_confidence
    justification = (justification if justification is not None
                     else _justification(claims, data_code_checks, gaps))
    if summary:
        summary = _align_summary(summary, recommendation)
    limitations = list(dict.fromkeys(limitations or []))
    if not justification:
        limitations.append(
            "No verified citation supports a stronger recommendation.")
    llm_info = (metadata or {}).get("llm") or {}
    judged = bool(llm_info.get("judged"))
    if lang == "es":
        limitations.append(
            "Veredictos revisados por el juez LLM; las citas fueron verificadas por código."
            if judged else
            "Fase 1: no se usa un LLM; las afirmaciones quedan como "
            "'Cannot be assessed' por diseño.")
    else:
        limitations.append(
            "Claims judged by the LLM; citations were verified by code."
            if judged else
            "Phase 1: no LLM is used; claims remain 'Cannot be assessed' by design.")
    return Dossier(
        paper_id=paper_id, title=title or paper_id, lang=lang,
        summary=(fit_summary(summary) if summary else
                 _summary(title or paper_id, claims, data_code_checks,
                          recommendation, confidence, lang)),
        claims=claims, data_code_check=data_code_checks, gaps=gaps, questions=questions,
        recommendation=recommendation, confidence=confidence, justification=justification,
        identifiers=identifiers or [], limitations=limitations, metadata=metadata or {})


def _cite_line(citation: Citation) -> str:
    location = f" ({citation.location})" if citation.location else ""
    quote = citation.quote.replace("\n", " ").strip()
    return f"  - `{citation.chunk_id}`{location} — \"{quote[:400]}\""


def render_markdown(dossier: Dossier) -> str:
    lines = [f"# Audit dossier — {dossier.title}", "",
             f"- **Paper ID:** `{dossier.paper_id}`",
             f"- **Language:** {dossier.lang}",
             "- **Generated by:** paper-auditor pipeline (no manual edits)", "",
             "## Summary", "", dossier.summary, ""]
    lines += ["## Main claims", ""]
    if dossier.claims:
        for index, claim in enumerate(dossier.claims, start=1):
            lines.append(f"{index}. **{claim.id}** — {claim.statement}")
            if claim.section:
                lines.append(f"   - Section: {claim.section}")
            if claim.claim_kind:
                lines.append(f"   - Kind: {claim.claim_kind}")
            if claim.reported_values:
                lines.append(f"   - Reported values: {', '.join(claim.reported_values)}")
    else:
        lines.append("- No claims could be extracted.")
    lines += ["", "## Evidence check", ""]
    if dossier.claims:
        for claim in dossier.claims:
            lines += [f"### {claim.id} — {claim.evaluation.value} "
                      f"(verdict: {claim.verdict.value}; "
                      f"`rubric_label`: {claim.rubric_label.value}; "
                      f"confidence: {claim.confidence})", "",
                      claim.notes or claim.reasoning or "No reasoning recorded.", "",
                      f"- Verification dimensions: textual={claim.textual_support.value}; "
                      f"data={claim.data_validation.value}; "
                      f"reproduction={claim.reproduction.value}", ""]
            if claim.verification_reason:
                lines += [f"- {claim.verification_reason}", ""]
            if claim.citations:
                lines.append("**Citations (verified verbatim against the source chunks):**")
                lines += [_cite_line(citation) for citation in claim.citations]
            else:
                lines.append("**Citations:** none verified.")
            lines.append("")
    else:
        lines += ["No claim-level evidence was available.", ""]
    lines += ["## Data and code check", ""]
    if dossier.data_code_check:
        for check in dossier.data_code_check:
            lines.append(f"- `{check.name}` — **{check.status.value}**: {check.detail}")
            for citation in check.citations[:2]:
                lines.append(_cite_line(citation))
    else:
        lines.append("- No data or code checks were possible.")
    lines += ["", "## Verification and reproduction", ""]
    verification = [check for check in dossier.data_code_check
                    if check.scope == "verification"]
    if verification:
        for check in verification:
            lines.append(f"- `{check.name}` — **{check.status.value}**: {check.detail}")
            for citation in check.citations[:2]:
                lines.append(_cite_line(citation))
    else:
        lines.append("- No numeric checks were applicable.")
    if dossier.limitations:
        lines += ["", "**Limitations recorded by the pipeline:**"]
        lines += [f"- {item}" for item in dict.fromkeys(dossier.limitations)]
    lines += ["", "## Reporting gaps", ""]
    documented = [gap for gap in dossier.gaps if gap.kind is GapKind.documented]
    missing = [gap for gap in dossier.gaps if gap.kind is GapKind.missing]
    lines += ["### Documented problems", ""]
    lines += [f"- {gap.text}" + (f" [{gap.category}]" if gap.category else "")
              + (f" (claims: {', '.join(gap.claim_ids)})" if gap.claim_ids else "")
              + (f" (`{gap.citations[0].chunk_id}`)"
                 if gap.citations else "") for gap in documented] or \
             ["- None demonstrated."]
    lines += ["", "### Missing information", ""]
    lines += [f"- {gap.text}" + (f" [{gap.category}]" if gap.category else "")
              + (f" (claims: {', '.join(gap.claim_ids)})" if gap.claim_ids else "")
              for gap in missing] or ["- None identified."]
    lines += ["", "## Questions for the authors", ""]
    lines += [f"{index}. {question}" for index, question in
              enumerate(dossier.questions, start=1)] or ["1. None."]
    lines += ["", "## Recommendation", "",
              f"**{dossier.recommendation.value}** (confidence: {dossier.confidence})", ""]
    if dossier.justification:
        lines.append("Cited justification:")
        lines += [_cite_line(citation) for citation in dossier.justification]
    else:
        lines.append("No verified citation supports a stronger recommendation; the conservative "
                     "default is retained.")
    if dossier.identifiers:
        lines += ["", "**Dataset identifiers detected in the paper:** " +
                  ", ".join(f"`{identifier}`" for identifier in dossier.identifiers)]
    lines.append("")
    return "\n".join(lines)


def write_dossier(dossier: Dossier, out_dir: str | Path) -> dict[str, str]:
    """Write JSON and Markdown, then re-validate the JSON from disk."""
    target = Path(out_dir) / dossier.paper_id
    target.mkdir(parents=True, exist_ok=True)
    json_path = target / "dossier.json"
    md_path = target / "dossier.md"
    json_path.write_text(json.dumps(dossier.model_dump(mode="json"), indent=2,
                                    ensure_ascii=False), encoding="utf-8")
    Dossier.model_validate(json.loads(json_path.read_text(encoding="utf-8")))
    md_path.write_text(render_markdown(dossier), encoding="utf-8")
    return {"json": str(json_path), "markdown": str(md_path)}
