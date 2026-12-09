"""CLI and linear Phase-1 pipeline.

Every stage is isolated: a failure is recorded and the run continues, always
producing a schema-valid dossier with claims marked "Cannot be assessed".

Changes in this version:
* Verification crash -> `unverified_copy` (citations dropped), never unverified citations.
* The claim list can no longer end up empty after verification (fallback claim).
* Inventory fallback uses the folder name as paper_id; no absolute path in metadata.
* `section_coverage` counts only real sections (not "Front matter"/"Body").
* PDF truncation by max_pages is reported as a limitation.
* Stage errors raised by gaps/questions are included in `limitations`.
* `elapsed_seconds` is taken after assembly (only the file write is excluded).
* A caller-supplied Config keeps its own out_dir/lang.
* `main()` really writes a minimal dossier if the pipeline dies.
* Identifiers are no longer searched in spreadsheet rows.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys

import time
from collections import Counter
from pathlib import Path

from paper_auditor.schema import NumericVerification
from paper_auditor.claims import PLACEHOLDER_NOTE, extract_placeholder_claims, extract_claims
from paper_auditor.config import Config
from paper_auditor.dossier import assemble_dossier, write_dossier
from paper_auditor.judge import apply_judgements, judge
from paper_auditor.llm import LLM, write_run_stats
from paper_auditor.gaps import (assess_gaps, build_gaps, dedupe_gaps,
                                methodology_flags, questions_for_authors)
from paper_auditor.ingest.code import execute_script, ingest_code
from paper_auditor.ingest.index import inventory, main_pdf, text_chunks_from_folder
from paper_auditor.ingest.pdf import extract_pdf_chunks
from paper_auditor.ingest.supplements import ingest_supplements
from paper_auditor.ingest.tables import extract_table_chunks
from paper_auditor.checks.consistency import run_consistency_checks
from paper_auditor.checks.numeric import run_checks
from paper_auditor.checks.recompute import run_recompute_checks
from paper_auditor.verification import apply_verification
from paper_auditor.schema import (Check, CheckStatus, Chunk, Citation, Claim, Dossier,
                                  EvaluationStatus, Gap, GapKind, Recommendation,
                                  RubricLabel, SubFinding, Verdict, fit_summary)
from paper_auditor.verify_citations import (describe_chunk, unverified_copy, verify_claim,
                                            was_downgraded)

IDENTIFIER_RES = [
    ("GEO", re.compile(r"\bGSE\d{3,7}\b")),
    ("SRA/ENA", re.compile(r"\b(?:SRP|PRJNA|PRJEB|ERP|SRR)\d{4,}\b")),
    ("dbGaP", re.compile(r"\bphs\d{6}(?:\.v\d+\.p\d+)?\b")),
    ("Zenodo/Figshare/Dryad",
     re.compile(r"\b10\.(?:5281/zenodo|6084/m9\.figshare|5061/dryad)\.\d+\b")),
    ("GitHub", re.compile(r"https?://github\.com/[\w.-]+/[\w.-]+")),
]
GENERIC_SECTIONS = {"", "front matter", "body", "unknown"}
PARSED_ONLY_NOTE = " (files were parsed; no reported result has been checked against them yet)"


def _stage(name: str, fn, default, errors: list[str]):
    try:
        return fn()
    except Exception as exc:
        errors.append(f"{name}: {type(exc).__name__}: {exc}")
        return default


def _evidence(chunk: Chunk) -> list[Citation]:
    quote = chunk.text[:240].strip()
    if len(quote) < 12:
        return []
    return [Citation(chunk_id=chunk.id, quote=quote, location=describe_chunk(chunk))]


def _detect_identifiers(chunks: list[Chunk]) -> list[str]:
    found: list[str] = []
    for chunk in chunks:
        if chunk.kind == "sheet":
            continue  # spreadsheet rows are data, not prose that cites repositories
        for _, pattern in IDENTIFIER_RES:
            for match in pattern.finditer(chunk.text):
                identifier = match.group(0).rstrip(".,;)")
                if identifier not in found:
                    found.append(identifier)
    return found[:25]


def _dedupe(chunks: list[Chunk], errors: list[str]) -> tuple[list[Chunk], int]:
    """Never drop a chunk: a colliding ID is renamed and the rename is recorded."""
    unique: dict[str, Chunk] = {}
    ordered: list[Chunk] = []
    collisions = 0
    for chunk in chunks:
        original = chunk.id
        if original in unique:
            collisions += 1
            suffix = 2
            while f"{original}~{suffix}" in unique:
                suffix += 1
            chunk = chunk.model_copy(update={"id": f"{original}~{suffix}"})
            errors.append(f"chunk id collision renamed: {original} -> {chunk.id}")
        unique[chunk.id] = chunk
        ordered.append(chunk)
    return ordered, collisions


def _title_from_readme(folder: Path) -> str:
    path = folder / "README.md"
    if not path.is_file():
        return ""
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip().lstrip("#").strip()
        if len(line) >= 8:
            return line[:200]
    return ""


def _fallback_claim(statement: str, reason: str) -> Claim:
    return Claim(
        id="C1", statement=statement, verdict=Verdict.cannot, rubric_label=RubricLabel.cannot,
        confidence="low", reasoning=f"{PLACEHOLDER_NOTE} {reason}".strip(),
        notes=f"{PLACEHOLDER_NOTE} {reason}".strip())


def run_review(paper_folder: str | Path, out_dir: str | Path = "outputs",
               lang: str = "en", cfg: Config | None = None) -> tuple[Dossier, dict[str, str]]:
    """Run the deterministic Phase-1 pipeline and write both dossier files."""
    started = time.perf_counter()
    folder = Path(paper_folder).expanduser()
    if cfg is None:
        cfg = Config.load(lang=lang, out_dir=out_dir)
        cfg.lang = lang if lang in {"en", "es"} else "en"
        cfg.out_dir = Path(out_dir)
    errors: list[str] = []
    limitations: list[str] = []

    inv = _stage("inventory", lambda: inventory(folder), None, errors)
    if inv is None:
        from paper_auditor.ingest.index import Inventory
        inv = Inventory(paper_id=folder.name or "paper", folder=folder,
                        missing=["inventory failed or folder missing"])
    paper_id = inv.paper_id
    chunks: list[Chunk] = []
    pdf_info: dict = {}
    scanned_unread = False
    llm = LLM(cfg)
    llm_issues = cfg.llm_issues()
    table_info: dict = {}
    profiles: list[dict] = []
    scripts: list[dict] = []

    pdf_path = _stage("locate_pdf", lambda: main_pdf(folder), None, errors)
    if pdf_path is None:
        limitations.append("No PDF was found; ingestion fell back to README text.")
    else:
        pdf_chunks, pdf_info = _stage(
            "pdf_ingest",
            lambda: extract_pdf_chunks(paper_id, pdf_path, max_pages=cfg.max_pages,
                                       llm=llm if not llm_issues else None, cfg=cfg),
            ([], {"error": "pdf ingest failed"}), errors)
        chunks.extend(pdf_chunks)
        scanned_unread = bool(pdf_info.get("scanned")) and not pdf_info.get("ocr_applied")
        if pdf_info.get("scanned"):
            limitations.append("PDF has little or no extractable text (scanned); "
                               "OCR fallback used or unavailable")
        if pdf_info.get("truncated"):
            limitations.append(f"PDF truncated by max_pages: read {pdf_info.get('pages_read')} "
                               f"of {pdf_info.get('pages')} pages.")
        if pdf_info.get("error"):
            limitations.append(f"PDF ingest error: {pdf_info['error']}")
        table_chunks, table_info = _stage(
            "table_ingest", lambda: extract_table_chunks(paper_id, pdf_path), ([], {}), errors)
        chunks.extend(table_chunks)
        if table_info.get("error"):
            limitations.append(f"Table ingest error: {table_info['error']}")

    supp_chunks, profiles = _stage(
        "supplement_ingest",
        lambda: ingest_supplements(paper_id, folder, files=inv.files,
                                   llm=llm if not llm_issues else None, cfg=cfg),
        ([], []), errors)
    chunks.extend(supp_chunks)
    code_chunks, scripts = _stage(
        "code_ingest", lambda: ingest_code(paper_id, folder), ([], []), errors)
    chunks.extend(code_chunks)

    if not chunks:
        fallback = _stage("readme_fallback", lambda: text_chunks_from_folder(paper_id, folder),
                          [], errors)
        chunks.extend(fallback)
        if not fallback:
            limitations.append("No readable text, data, code or README chunks were available.")
    chunk_count_raw = len(chunks)
    chunks, collisions = _dedupe(chunks, errors)

    title = (pdf_info.get("title") or _title_from_readme(folder)
             or (folder.name if folder.name else paper_id))[:200]

    claim_stats: dict = {}
    if llm_issues:
        claim_stats["llm_claims_error"] = "; ".join(llm_issues)
        extractor = lambda: extract_placeholder_claims(chunks, cfg.max_claims, stats=claim_stats)
    else:
        extractor = lambda: extract_claims(chunks, llm, cfg.max_claims, stats=claim_stats)
    claims: list[Claim] = _stage("claims", extractor, [], errors)
    extracted_any = bool(claims)
    citation_stats = {"accepted": 0, "rejected": 0}
    degraded_reason = "; ".join(llm_issues)
    llm_meta = {"provider": cfg.provider, "enabled": not llm_issues,
                "judged": 0, "failed": 0, "reason": degraded_reason,
                "context_token_budget": cfg.context_token_budget, "context_truncated": 0,
                "llm_claims": "llm_claims_error" not in claim_stats,
                "claims_context": claim_stats.get("context") or {}}
    if cfg.claims_only:
        limitations.append("Claims-only mode: verdict judge skipped.")
    elif scanned_unread:
        limitations.append("Scanned PDF without OCR text: no verdicts were inferred.")
    elif llm_issues:
        limitations.append(f"LLM judge disabled ({degraded_reason}); Phase 1 verdicts retained.")
    else:
        results, reason = _stage(
            "llm_judge", lambda: judge(claims, chunks, llm), ({}, "judge stage failed"), errors)
        truncated = sum(bool(item.get("truncated")) for item in llm.context_usage)
        llm_meta["context_truncated"] = truncated
        if truncated:
            limitations.append(
                f"LLM context truncated for {truncated} claim(s) to respect "
                f"CONTEXT_TOKEN_BUDGET={cfg.context_token_budget}; citations remain "
                "verified against full chunks.")
        citation_stats["rejected"] += llm.citation_rejects
        if results:
            llm_meta["judged"] = apply_judgements(claims, results, cfg.provider)
        else:
            llm_meta["failed"] = 1
            degraded_reason = reason
            limitations.append(f"LLM judge unavailable ({reason}); Phase 1 verdicts retained.")
    chunks_by_id = {chunk.id: chunk for chunk in chunks}
    verified_claims: list[Claim] = []
    for claim in claims:
        had_citations = bool(claim.citations)
        checked, issues = _stage(
            "verify_citations", lambda claim=claim: verify_claim(claim, chunks_by_id),
            unverified_copy(claim), errors)  # on a crash every citation is dropped
        citation_stats["accepted"] += len(checked.citations)
        citation_stats["rejected"] += sum(
            1 for issue in issues if "unknown chunk_id" in issue or "quote not found" in issue)
        if had_citations and not checked.citations:
            limitations.append(f"{claim.id} dropped: no citation survived verification.")
            continue
        verified_claims.append(checked)
        if issues and was_downgraded(issues):
            limitations.append(f"{claim.id}: citation verification downgraded the verdict "
                               "to Cannot be assessed.")
    claims = verified_claims
    if scanned_unread:
        for claim in claims:
            claim.verdict = Verdict.cannot
            claim.rubric_label = RubricLabel.cannot
            claim.evaluation = EvaluationStatus.not_evaluated
            claim.confidence = "low"
    if not claims:
        if extracted_any:
            claims = [_fallback_claim(
                "No claim could be presented: none kept a verified citation.",
                "Every extracted claim lost its citations in verification.")]
        else:
            claims = [_fallback_claim(
                "No claim could be extracted from the supplied materials.",
                "No readable claim-bearing text was available.")]

    text_chunks = [chunk for chunk in chunks if chunk.kind == "text"]
    data_checks: list[Check] = []
    if pdf_path is None:
        data_checks.append(Check(name="pdf_text", status=CheckStatus.cannot_run,
                                 detail="No PDF was supplied."))
    elif pdf_info.get("scanned"):
        data_checks.append(Check(name="pdf_text", status=CheckStatus.cannot_run,
                                 detail=f"Scanned PDF ({pdf_info.get('pages', 0)} pages) with no "
                                        "extractable text; OCR not applied."))
    elif pdf_info.get("error"):
        data_checks.append(Check(name="pdf_text", status=CheckStatus.cannot_run,
                                 detail=f"PDF could not be read: {pdf_info['error']}"))
    else:
        sample = next((chunk for chunk in text_chunks if len(chunk.text) >= 80),
                      text_chunks[0] if text_chunks else None)
        data_checks.append(Check(
            name="pdf_text",
            status=CheckStatus.passed if text_chunks else CheckStatus.cannot_run,
            detail=(f"{pdf_info.get('pages_read') or pdf_info.get('pages', 0)} pages read with "
                    f"{pdf_info.get('reader')}; {len(text_chunks)} paragraph chunks."
                    if text_chunks else
                    f"{pdf_info.get('pages', 0)} pages read with {pdf_info.get('reader')}, but "
                    "no paragraph chunk met the minimum text length."),
            citations=_evidence(sample) if sample else []))
    if not pdf_path:
        data_checks.append(Check(name="tables_figures", status=CheckStatus.cannot_run,
                                 detail="No PDF, so no tables or figures could be extracted."))
    else:
        caption_count = table_info.get("captions", 0)
        data_checks.append(Check(
            name="tables_figures",
            status=CheckStatus.passed if caption_count else CheckStatus.cannot_run,
            detail=(f"{table_info.get('tables', 0)} extracted table grid(s), "
                    f"{table_info.get('figures', 0)} figure chunk(s), "
                    f"{caption_count} table/figure chunk(s).")
            if caption_count else "No table or figure captions detected."))
    ingested = [profile for profile in profiles if profile.get("status") == "ingested"]
    profiled = [profile for profile in profiles if profile.get("status") == "profiled"]
    unreadable = [profile for profile in profiles if profile.get("status") == "unreadable"]
    total_rows = sum(profile.get("rows") or 0 for profile in profiles)
    unreadable_notes = [f"{profile['path']}: {profile.get('reason') or profile.get('error')}"
                        for profile in unreadable]
    if not inv.has_data and not inv.has_supplements:
        data_checks.append(Check(name="data_supplements", status=CheckStatus.cannot_run,
                                 detail="No data or supplement files were found anywhere "
                                        "in the folder."))
    else:
        # An unparsed or oversized file limits the check; it is not a failed check.
        status = (CheckStatus.cannot_run if unreadable or profiled
                  else CheckStatus.passed)
        detail = (f"{len(profiles)} data/supplement file(s): {len(ingested)} ingested, "
                  f"{len(profiled)} profiled only, {len(unreadable)} unreadable; "
                  f"{total_rows} profiled rows.")
        if unreadable_notes:
            detail += " Not parsed: " + "; ".join(unreadable_notes)
        if status is CheckStatus.passed:
            detail += PARSED_ONLY_NOTE  # "passed" here means readable, not verified
        data_checks.append(Check(name="data_supplements", status=status, detail=detail))
    if scripts:
        inspected = "; ".join(
            f"{s['path']} ({s['language']}, deps={','.join(s.get('dependencies') or []) or 'none'}, "
            f"inputs={','.join(s.get('inputs') or []) or 'none'}, "
            f"outputs={','.join(s.get('outputs') or []) or 'none'})" for s in scripts)
        if cfg.allow_code_execution:
            runs = _stage(
                "code_execution",
                lambda: [execute_script(folder / s["path"], folder, cfg.code_exec_timeout_s)
                         for s in scripts], [], errors)
            failures = [r for r in runs if r["status"] != "executed"]
            detail = (f"{len(scripts)} code file(s) inspected; opt-in execution: "
                      f"{len(runs) - len(failures)} ran, {len(failures)} failed/timed out. "
                      f"Execution alone does not reproduce reported results. "
                      f"Runs: {runs}")
            data_checks.append(Check(
                name="code", status=(CheckStatus.cannot_run if not runs else
                                     CheckStatus.failed if failures else CheckStatus.passed),
                detail=detail[:3000]))
        else:
            data_checks.append(Check(
                name="code", status=CheckStatus.cannot_run,
                detail=f"{len(scripts)} code file(s) inspected (not executed; "
                       f"set ALLOW_CODE_EXECUTION=1 to run): {inspected}"))
    else:
        data_checks.append(Check(name="code", status=CheckStatus.cannot_run,
                                 detail="No analysis code was supplied."))
    inventory_detail = ("All expected folder items present." if not inv.missing
                        else "Not present in the supplied folder: " + "; ".join(inv.missing))
    data_checks.append(Check(
        name="inventory",
        status=CheckStatus.passed if inv.has_pdf else CheckStatus.cannot_run,
        detail=inventory_detail))
    numeric_started = time.perf_counter()
    numeric_checks, checks_by_claim = _stage(
        "numeric_checks",
        lambda: run_checks(claims, chunks, cfg.numeric_timeout_s), ([], {}), errors)
    numeric_elapsed = round(time.perf_counter() - numeric_started, 3)
    consistency_checks, consistency_by_claim = _stage(
        "consistency_checks", lambda: run_consistency_checks(claims, chunks), ([], {}), errors)
    recompute_checks, recompute_by_claim = _stage(
        "recompute_checks",
        lambda: run_recompute_checks(claims, chunks, folder, inv.files), ([], {}), errors)
    data_checks.extend(numeric_checks + consistency_checks + recompute_checks)
    for claim in claims:
        for check in [*checks_by_claim.get(claim.id, []),
                      *consistency_by_claim.get(claim.id, []),
                      *recompute_by_claim.get(claim.id, [])]:
            claim.checks.append(check)
            if check.status is CheckStatus.failed and check.citations:
                claim.sub_findings.append(SubFinding(
                    text=f"{check.name}: {check.detail}", citations=check.citations,
                    contradicted=True))
                if claim.verdict is Verdict.supported:
                    claim.verdict = Verdict.partial
                    claim.confidence = "low"
                    claim.sync_rubric()
    for claim in claims:  # final overall verdict from the recorded dimensions
        apply_verification(claim)

    # Author questions cover paper-level absences only; parsing limits stay limitations.
    missing: list[str] = []
    if not inv.has_code:
        missing.append("analysis code or scripts")
    if not inv.has_data and not inv.has_supplements:
        missing.append("data or supplementary materials")
    limitations.extend(f"Unparsed file: {note}" for note in unreadable_notes)
    if profiled:
        limitations.append("Partially parsed data files (sheet inventory only): "
                           + ", ".join(profile["path"] for profile in profiled))
    if not text_chunks and pdf_path is not None:
        limitations.append("The PDF yielded no paragraph text chunks; claims rely on other materials.")
    limitations.extend(f"Pipeline stage failure: {error}" for error in errors)
    gap_stats: dict = {}
    assessment = None
    if llm_issues or cfg.claims_only or scanned_unread:
        gap_stats["skipped"] = ("; ".join(llm_issues) or "claims-only mode"
                                if not scanned_unread else "scanned PDF without OCR text")
    else:
        assessment = _stage(
            "gaps",
            lambda: assess_gaps(claims, data_checks, inv.to_dict(), limitations, chunks,
                                llm, cfg.lang, stats=gap_stats),
            None, errors)
    gaps: list[Gap] = []
    questions: list[str] = []
    gap_summary: str | None = None
    gap_recommendation: Recommendation | None = None
    gap_confidence: str | None = None
    gap_justification: list[Citation] = []
    if assessment is None:
        limitations.append("LLM gap analysis unavailable; deterministic gaps fallback used.")
        gaps = _stage("gaps_fallback", lambda: build_gaps(data_checks, missing, claims), [], errors)
        questions = _stage("questions_fallback", lambda: questions_for_authors(gaps), [], errors)
    else:
        gaps = list(assessment.gaps)
        check_claim = {id(check): claim_id
                       for claim_id, items in checks_by_claim.items() for check in items}
        gaps += [Gap(kind=GapKind.documented, text=f"{check.name}: {check.detail}",
                     citations=check.citations, category="numerical_inconsistency",
                     claim_ids=[check_claim[id(check)]] if id(check) in check_claim else [])
                 for check in numeric_checks
                 if check.status is CheckStatus.failed and check.citations]
        gaps += [gap for gap in _stage("gaps_missing", lambda: build_gaps([], missing), [], errors)
                 if gap.kind is GapKind.missing and gap not in gaps]
        questions = assessment.questions or _stage(
            "questions_fallback", lambda: questions_for_authors(gaps), [], errors)
        gap_summary = assessment.summary or None
        gap_recommendation = assessment.recommendation
        gap_confidence = assessment.confidence
        gap_justification = assessment.justification
        limitations.extend(f"Pipeline stage failure: {error}" for error in errors)
        llm_meta["gaps"] = {"tokens_estimate": gap_stats.get("context", {}).get("tokens_estimate"),
                            "dropped_citations": assessment.dropped_citations,
                            "summary_words": gap_stats.get("summary_words")}

    # Parsing limits are technical, never author faults; causal-language flags too.
    gaps += [Gap(kind=GapKind.missing, category="parsing_limitation",
                 text=f"Parsing limitation (not a paper defect): {note}")
             for note in unreadable_notes]
    gaps += methodology_flags(claims, [chunk.text for chunk in chunks if chunk.kind == "text"])
    gaps = dedupe_gaps(gaps)
    if assessment is not None and not questions:
        questions = questions_for_authors(gaps)
    elif assessment is None:
        questions = _stage("questions_final", lambda: questions_for_authors(gaps),
                           questions, errors)

    text_total = sum(1 for chunk in chunks if chunk.kind == "text")
    named_sections = sum(1 for chunk in chunks if chunk.kind == "text"
                         and (chunk.section or "").strip().lower() not in GENERIC_SECTIONS)
    index_digest = hashlib.sha1()
    for chunk in sorted(chunks, key=lambda item: item.id):
        index_digest.update(chunk.id.encode("utf-8"))
        index_digest.update(hashlib.sha1(chunk.text.encode("utf-8")).hexdigest().encode("ascii"))
    inventory_meta = inv.to_dict()
    inventory_meta["folder"] = folder.name  # never leak an absolute path
    llm_stages = []
    if llm_meta.get("llm_claims"):
        llm_stages.append("claims")
    if llm_meta.get("judged"):
        llm_stages.append("judge")
    if assessment is not None:
        llm_stages.append("gaps")
    if pdf_info.get("ocr_applied"):
        llm_stages.append("ocr")
    metadata = {
        "phase": 2 if llm_stages else 1,
        "llm_stages": llm_stages,
        "deterministic": not bool(llm_meta["judged"]),
        "inventory": inventory_meta,
        "pdf": pdf_info,
        "tables": table_info,
        "supplement_profiles": profiles,
        "code_files": scripts,
        "chunk_count": len(chunks),
        "chunk_count_raw": chunk_count_raw,
        "chunk_collisions": collisions,
        "chunk_kinds": {},
        "claims": claim_stats,
        "citation_stats": citation_stats,
        "gaps": gap_stats,
        "llm": llm_meta,
        "section_coverage": (round(named_sections / text_total, 3) if text_total else 0.0),
        "index_sha1": index_digest.hexdigest(),
        "stage_errors": errors,
        "elapsed_seconds": 0.0,
    }
    for chunk in chunks:
        metadata["chunk_kinds"][chunk.kind] = metadata["chunk_kinds"].get(chunk.kind, 0) + 1

    try:
        dossier = assemble_dossier(
            paper_id=paper_id, title=title, claims=claims, data_code_checks=data_checks,
            gaps=gaps, questions=questions, lang=cfg.lang,
            identifiers=_detect_identifiers(chunks), metadata=metadata, limitations=limitations,
            summary=gap_summary, recommendation=gap_recommendation,
            confidence=gap_confidence, justification=gap_justification)
    except Exception as exc:
        errors.append(f"dossier_assembly: {type(exc).__name__}: {exc}")
        dossier = Dossier(
            paper_id=paper_id, title=title or paper_id, lang=cfg.lang,
            summary=fit_summary("Degraded audit dossier: a pipeline assembly error occurred. "
                                "No claim is assessed."),
            claims=[_fallback_claim("Dossier assembly degraded; no claim could be presented.",
                                    "A dossier-assembly error was recorded by the pipeline.")],
            recommendation=Recommendation.major, confidence="low",
            limitations=[f"Dossier assembly error: {type(exc).__name__}: {exc}"],
            metadata=metadata)
    # Measured after assembly; only the file write is left out.
    dossier.metadata["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    paths = write_dossier(dossier, cfg.out_dir)
    numeric_stats = {"numeric_timeout_s": cfg.numeric_timeout_s,
                     "numeric_elapsed_s": numeric_elapsed,
                     "numeric_checks": len(numeric_checks),
                     "numeric_failed": sum(c.status is CheckStatus.failed for c in numeric_checks),
                     "numeric_cannot_run": sum(c.status is CheckStatus.cannot_run
                                               for c in numeric_checks),
                     "consistency_checks": len(consistency_checks),
                     "consistency_failed": sum(c.status is CheckStatus.failed
                                               for c in consistency_checks),
                     "recompute_checks": len(recompute_checks),
                     "recompute_failed": sum(c.status is CheckStatus.failed
                                             for c in recompute_checks),
                     "ocr_applied": bool(pdf_info.get("ocr_applied")),
                     "ocr_pages": pdf_info.get("ocr_pages") or [],
                     "ocr_omitted": pdf_info.get("ocr_omitted") or []}
    paths["run_stats"] = str(write_run_stats(llm, cfg.out_dir / paper_id,
                                             degraded_reason, numeric_stats))
    return dossier, paths


def _emergency_dossier(folder: Path, out_dir: Path, exc: Exception) -> str | None:
    """Last resort: a minimal schema-valid dossier written as plain JSON."""
    try:
        paper_id = folder.name or "paper"
        dossier = Dossier(
            paper_id=paper_id, title=paper_id,
            summary=fit_summary("The audit pipeline failed before producing a review. "
                                "No claim is assessed."),
            claims=[_fallback_claim("Pipeline failed; no claim could be presented.",
                                    "A fatal pipeline error was recorded.")],
            recommendation=Recommendation.major, confidence="low",
            limitations=[f"Fatal pipeline error: {type(exc).__name__}: {exc}"])
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{paper_id}.json"
        path.write_text(dossier.model_dump_json(indent=2), encoding="utf-8")
        return str(path)
    except Exception:
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reproduce-audit one paper folder (Phase 1).")
    parser.add_argument("paper_folder", nargs="?", default=None,
                        help="folder containing paper.pdf, data/, supplements/")
    parser.add_argument("--collection", default=None,
                        help="outputs root with per-paper dossiers: write a collection summary")
    parser.add_argument("--out", default="outputs", help="output directory (default: outputs)")
    parser.add_argument("--lang", choices=["en", "es"], default="en", help="dossier language")
    parser.add_argument("--no-llm", action="store_true", help="force the Phase-1 degraded mode")
    parser.add_argument("--claims-only", action="store_true",
                        help="extract claims with the LLM, skip the verdict judge")
    args = parser.parse_args(argv)
    if args.collection:
        from paper_auditor.collection import (build_collection_report, load_dossiers,
                                              render_collection_markdown)

        dossiers = load_dossiers(args.collection)
        report = build_collection_report(dossiers)
        target = Path(args.out)
        target.mkdir(parents=True, exist_ok=True)
        (target / "collection_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        (target / "collection_report.md").write_text(
            render_collection_markdown(report), encoding="utf-8")
        print(f"collection: {len(dossiers)} paper(s), "
              f"{len(report['shared_datasets'])} shared dataset identifier(s), "
              f"{len(report['conflicting_findings'])} potential conflict(s)")
        print(f"json: {target / 'collection_report.json'}")
        print(f"markdown: {target / 'collection_report.md'}")
        return 0
    if not args.paper_folder:
        parser.error("paper_folder is required unless --collection is given")
    cfg = Config.load(lang=args.lang, out_dir=args.out)
    cfg.no_llm = args.no_llm
    cfg.claims_only = args.claims_only
    try:
        dossier, paths = run_review(args.paper_folder, out_dir=args.out, lang=args.lang, cfg=cfg)
    except Exception as exc:  # last-resort guarantee: never leave the user without a dossier
        print(f"FATAL: {type(exc).__name__}: {exc}", file=sys.stderr)
        emergency = _emergency_dossier(Path(args.paper_folder), Path(args.out), exc)
        if emergency:
            print(f"minimal dossier written: {emergency}", file=sys.stderr)
            return 0
        return 1
    run_stats = json.loads(Path(paths["run_stats"]).read_text(encoding="utf-8"))
    counts = Counter(claim.verdict.value for claim in dossier.claims)
    cites = dossier.metadata.get("citation_stats") or {}
    costs = run_stats.get("cost") or []
    free_tier = ("yes" if any("free tier" in str(item) for item in costs)
                 else "unknown" if all(str(item) == "unknown" for item in costs) else "no")
    print(f"paper_id: {dossier.paper_id}")
    print(f"verdict: {dossier.recommendation.value} ({dossier.confidence} confidence)")
    print("claims by verdict: " + ", ".join(f"{name}={count}"
                                            for name, count in sorted(counts.items())))
    print(f"citations: accepted={cites.get('accepted', 0)} rejected={cites.get('rejected', 0)}")
    print(f"elapsed_seconds: {dossier.metadata.get('elapsed_seconds')}")
    print(f"tokens: in={run_stats.get('tokens_in', 0)} out={run_stats.get('tokens_out', 0)}")
    print(f"cost: {', '.join(str(item) for item in costs) or 'none'}")
    print(f"llm_calls: {run_stats.get('calls', 0)} status_429: {run_stats.get('status_429', 0)}")
    print(f"free_tier: {free_tier}")
    print(f"markdown: {paths['markdown']}")
    print(f"json: {paths['json']}")
    print(f"stats: {paths['run_stats']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())