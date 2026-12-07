"""CLI and linear Phase-1 pipeline.

Every stage is isolated: a failure is recorded and the run continues, always
producing a schema-valid dossier with claims marked "Cannot be assessed".
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
import time
from pathlib import Path

from paper_auditor.claims import PLACEHOLDER_NOTE, extract_placeholder_claims
from paper_auditor.config import Config
from paper_auditor.dossier import assemble_dossier, write_dossier
from paper_auditor.gaps import build_gaps, questions_for_authors
from paper_auditor.ingest.code import ingest_code
from paper_auditor.ingest.index import inventory, main_pdf, text_chunks_from_folder
from paper_auditor.ingest.pdf import extract_pdf_chunks
from paper_auditor.ingest.supplements import ingest_supplements
from paper_auditor.ingest.tables import extract_table_chunks
from paper_auditor.schema import (Check, CheckStatus, Chunk, Citation, Claim, Dossier,
                                  Recommendation, RubricLabel, Verdict)
from paper_auditor.verify_citations import describe_chunk, verify_claim

IDENTIFIER_RES = [
    ("GEO", re.compile(r"\bGSE\d{3,7}\b")),
    ("SRA/ENA", re.compile(r"\b(?:SRP|PRJNA|PRJEB|ERP|SRR)\d{4,}\b")),
    ("dbGaP", re.compile(r"\bphs\d{6}(?:\.v\d+\.p\d+)?\b")),
    ("Zenodo/Figshare/Dryad",
     re.compile(r"\b10\.(?:5281/zenodo|6084/m9\.figshare|5061/dryad)\.\d+\b")),
    ("GitHub", re.compile(r"https?://github\.com/[\w.-]+/[\w.-]+")),
]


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


def run_review(paper_folder: str | Path, out_dir: str | Path = "outputs",
               lang: str = "en", cfg: Config | None = None) -> tuple[Dossier, dict[str, str]]:
    """Run the deterministic Phase-1 pipeline and write both dossier files."""
    started = time.perf_counter()
    folder = Path(paper_folder).expanduser()
    cfg = cfg or Config.load(lang=lang, out_dir=out_dir)
    cfg.lang = lang if lang in {"en", "es"} else "en"
    cfg.out_dir = Path(out_dir)
    errors: list[str] = []
    limitations: list[str] = []

    inv = _stage("inventory", lambda: inventory(folder), None, errors)
    if inv is None:
        from paper_auditor.ingest.index import Inventory
        inv = Inventory(paper_id="paper", folder=folder,
                        missing=["inventory failed or folder missing"])
    paper_id = inv.paper_id
    chunks: list[Chunk] = []
    pdf_info: dict = {}
    table_info: dict = {}
    profiles: list[dict] = []
    scripts: list[dict] = []

    pdf_path = _stage("locate_pdf", lambda: main_pdf(folder), None, errors)
    if pdf_path is None:
        limitations.append("No PDF was found; ingestion fell back to README text.")
    else:
        pdf_chunks, pdf_info = _stage(
            "pdf_ingest",
            lambda: extract_pdf_chunks(paper_id, pdf_path, max_pages=cfg.max_pages),
            ([], {"error": "pdf ingest failed"}), errors)
        chunks.extend(pdf_chunks)
        if pdf_info.get("scanned"):
            limitations.append("PDF appears to contain no extractable text (scanned PDF); "
                               "OCR was not applied in Phase 1.")
        if pdf_info.get("error"):
            limitations.append(f"PDF ingest error: {pdf_info['error']}")
        table_chunks, table_info = _stage(
            "table_ingest", lambda: extract_table_chunks(paper_id, pdf_path), ([], {}), errors)
        chunks.extend(table_chunks)
        if table_info.get("error"):
            limitations.append(f"Table ingest error: {table_info['error']}")

    supp_chunks, profiles = _stage(
        "supplement_ingest",
        lambda: ingest_supplements(paper_id, folder, files=inv.files), ([], []), errors)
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
    claims: list[Claim] = _stage(
        "claims",
        lambda: extract_placeholder_claims(chunks, cfg.max_claims, stats=claim_stats),
        [], errors)
    if not claims:
        claims = [Claim(
            id="C1", statement="No claim could be extracted from the supplied materials.",
            verdict=Verdict.cannot, rubric_label=RubricLabel.cannot, confidence="low",
            reasoning=PLACEHOLDER_NOTE + " No readable claim-bearing text was available.",
            notes=PLACEHOLDER_NOTE + " No readable claim-bearing text was available.")]
    chunks_by_id = {chunk.id: chunk for chunk in chunks}
    verified_claims: list[Claim] = []
    for claim in claims:
        had_citations = bool(claim.citations)
        checked, issues = _stage(
            "verify_citations", lambda claim=claim: verify_claim(claim, chunks_by_id),
            (claim, ["verification failed"]), errors)
        if had_citations and not checked.citations:
            limitations.append(f"{claim.id} dropped: no citation survived verification.")
            continue
        verified_claims.append(checked)
        if issues and any("downgraded" in issue for issue in issues):
            limitations.append(f"{claim.id}: citation verification downgraded the placeholder.")
    claims = verified_claims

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
        data_checks.append(Check(
            name="pdf_text",
            status=CheckStatus.passed if text_chunks else CheckStatus.cannot_run,
            detail=(f"{pdf_info.get('pages', 0)} pages read with {pdf_info.get('reader')}; "
                    f"{len(text_chunks)} paragraph chunks." if text_chunks else
                    f"{pdf_info.get('pages', 0)} pages read with {pdf_info.get('reader')}, but "
                    "no paragraph chunk met the minimum text length."),
            citations=_evidence(text_chunks[0]) if text_chunks else []))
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
        data_checks.append(Check(name="data_supplements", status=status, detail=detail))
    data_checks.append(Check(
        name="code",
        status=CheckStatus.cannot_run,
        detail=(f"{len(scripts)} code file(s) discovered; Phase 1 never executes code."
                if scripts else "No analysis code was supplied.")))
    inventory_detail = ("All expected folder items present." if not inv.missing
                        else "Not present in the supplied folder: " + "; ".join(inv.missing))
    data_checks.append(Check(
        name="inventory",
        status=CheckStatus.passed if inv.has_pdf else CheckStatus.cannot_run,
        detail=inventory_detail))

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
    gaps = _stage("gaps", lambda: build_gaps(data_checks, missing), [], errors)
    questions = _stage("questions", lambda: questions_for_authors(gaps), [], errors)

    text_total = sum(1 for chunk in chunks if chunk.kind == "text")
    named_sections = sum(1 for chunk in chunks if chunk.kind == "text"
                         and chunk.section and chunk.section != "Front matter")
    index_digest = hashlib.sha1()
    for chunk in sorted(chunks, key=lambda item: item.id):
        index_digest.update(chunk.id.encode("utf-8"))
        index_digest.update(hashlib.sha1(chunk.text.encode("utf-8")).hexdigest().encode("ascii"))
    metadata = {
        "phase": 1,
        "deterministic": True,
        "inventory": inv.to_dict(),
        "pdf": pdf_info,
        "tables": table_info,
        "supplement_profiles": profiles,
        "code_files": scripts,
        "chunk_count": len(chunks),
        "chunk_count_raw": chunk_count_raw,
        "chunk_collisions": collisions,
        "chunk_kinds": {},
        "claims": claim_stats,
        "section_coverage": (round(named_sections / text_total, 3) if text_total else 0.0),
        "index_sha1": index_digest.hexdigest(),
        "stage_errors": errors,
        "elapsed_seconds": 0.0,
    }
    for chunk in chunks:
        metadata["chunk_kinds"][chunk.kind] = metadata["chunk_kinds"].get(chunk.kind, 0) + 1

    metadata["elapsed_seconds"] = round(time.perf_counter() - started, 3)

    try:
        dossier = assemble_dossier(
            paper_id=paper_id, title=title, claims=claims, data_code_checks=data_checks,
            gaps=gaps, questions=questions, lang=cfg.lang,
            identifiers=_detect_identifiers(chunks), metadata=metadata, limitations=limitations)
    except Exception as exc:
        errors.append(f"dossier_assembly: {type(exc).__name__}: {exc}")
        from paper_auditor.schema import fit_summary
        fallback = Claim(
            id="C1", statement="Dossier assembly degraded; no claim could be presented.",
            verdict=Verdict.cannot, rubric_label=RubricLabel.cannot, confidence="low",
            reasoning="A dossier-assembly error was recorded by the pipeline.",
            notes="A dossier-assembly error was recorded by the pipeline.")
        dossier = Dossier(
            paper_id=paper_id, title=title or paper_id, lang=cfg.lang,
            summary=fit_summary("Degraded audit dossier: a pipeline assembly error occurred. "
                                "No claim is assessed."),
            claims=[fallback], recommendation=Recommendation.major, confidence="low",
            limitations=[f"Dossier assembly error: {type(exc).__name__}: {exc}"],
            metadata=metadata)
    paths = write_dossier(dossier, cfg.out_dir)
    return dossier, paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reproduce-audit one paper folder (Phase 1).")
    parser.add_argument("paper_folder", help="folder containing paper.pdf, data/, supplements/")
    parser.add_argument("--out", default="outputs", help="output directory (default: outputs)")
    parser.add_argument("--lang", choices=["en", "es"], default="en", help="dossier language")
    args = parser.parse_args(argv)
    try:
        dossier, paths = run_review(args.paper_folder, out_dir=args.out, lang=args.lang)
    except Exception as exc:  # last-resort guarantee: never leave the user without a dossier
        print(f"FATAL: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(f"paper_id: {dossier.paper_id}")
    print(f"verdict: {dossier.recommendation.value} ({dossier.confidence} confidence)")
    print(f"markdown: {paths['markdown']}")
    print(f"json: {paths['json']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
