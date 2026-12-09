"""Benchmark harness: per-paper runtime, coverage and verdict-dimension metrics.

Runs the deterministic pipeline (--no-llm) over every folder in a papers root
and writes benchmark_report.json. No LLM calls, no network, no costs incurred;
token/cost metrics are taken from run_stats when a real run produced them.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from paper_auditor.config import Config
from paper_auditor.schema import Dossier
from review import run_review


def summarize(dossier: Dossier, peak_mb: float) -> dict:
    meta = dossier.metadata or {}
    profiles = meta.get("supplement_profiles") or []
    parsing = Counter(p.get("status") for p in profiles if isinstance(p, dict))
    total_files = sum(parsing.values())
    claims = dossier.claims
    reproduced = sum(1 for c in claims if c.reproduction.value == "Reproduced")
    discrepancy = sum(1 for c in claims if c.reproduction.value == "Discrepancy detected")
    attempts = reproduced + discrepancy
    citations = meta.get("citation_stats") or {}
    accepted = citations.get("accepted", 0)
    rejected = citations.get("rejected", 0)
    return {
        "paper_id": dossier.paper_id,
        "elapsed_s": meta.get("elapsed_seconds"),
        "peak_memory_mb": (round(peak_mb, 1) if peak_mb is not None else None),
        "chunks": meta.get("chunk_count"),
        "chunk_kinds": meta.get("chunk_kinds") or {},
        "pdf_pages": (meta.get("pdf") or {}).get("pages"),
        "pages_with_text": (meta.get("pdf") or {}).get("pages_with_text"),
        "pages_scanned": (meta.get("pdf") or {}).get("pages_scanned"),
        "claims": len(claims),
        "verdicts": dict(Counter(c.verdict.value for c in claims)),
        "rubric": dict(Counter(c.rubric_label.value for c in claims)),
        "textual_support": dict(Counter(c.textual_support.value for c in claims)),
        "data_validation": dict(Counter(c.data_validation.value for c in claims)),
        "reproduction": dict(Counter(c.reproduction.value for c in claims)),
        "false_verified": sum(1 for c in claims
                              if c.rubric_label.value == "Verified"
                              and c.textual_support.value != "Supported"),
        "citation_acceptance_rate": (round(accepted / (accepted + rejected), 4)
                                     if accepted + rejected else None),
        "reproduction_success_rate": (round(reproduced / attempts, 4) if attempts else None),
        "checks_by_status": dict(Counter(c.status.value for c in dossier.data_code_check)),
        "parsing_coverage": (round(parsing.get("ingested", 0) / total_files, 4)
                             if total_files else None),
        "supplement_statuses": dict(parsing),
        "recommendation": dossier.recommendation.value,
        "confidence": dossier.confidence,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark paper-auditor (--no-llm).")
    parser.add_argument("papers_root", nargs="?", default="papers")
    parser.add_argument("--out", default="benchmark-out")
    args = parser.parse_args(argv)
    root = Path(args.papers_root)
    folders = sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
    report = []
    for folder in folders:
        # No tracemalloc: tracing allocations distorts runtimes several-fold.
        cfg = Config(lang="en", out_dir=Path(args.out), no_llm=True)
        dossier, _ = run_review(folder, cfg=cfg)
        row = summarize(dossier, None)
        report.append(row)
        print(f"{row['paper_id']}: {row['elapsed_s']}s claims={row['claims']} "
              f"rubric={row['rubric']} checks={row['checks_by_status']} "
              f"parsing={row['parsing_coverage']}")
    out_path = Path(args.out) / "benchmark_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"report: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
