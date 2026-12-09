"""Phase 7: benchmark summary metrics and retrieval cache equivalence."""
from __future__ import annotations

from benchmark import summarize
from paper_auditor.retrieve import retrieve
from paper_auditor.schema import (Chunk, Claim, DataValidation, Dossier,
                                  ReproductionStatus, RubricLabel, TextualSupport,
                                  Verdict)


def _dossier():
    claim = Claim(id="C1", statement="Result reported here.", verdict=Verdict.supported,
                  rubric_label=RubricLabel.verified,
                  textual_support=TextualSupport.supported,
                  data_validation=DataValidation.passed,
                  reproduction=ReproductionStatus.reproduced)
    return Dossier(paper_id="demo", title="Demo", summary="Short.", claims=[claim],
                   metadata={"elapsed_seconds": 1.5, "chunk_count": 3,
                             "citation_stats": {"accepted": 9, "rejected": 1},
                             "supplement_profiles": [{"status": "ingested"},
                                                     {"status": "unreadable"}]})


def test_summarize_metrics():
    row = summarize(_dossier(), 12.34)
    assert row["false_verified"] == 0
    assert row["citation_acceptance_rate"] == 0.9
    assert row["reproduction_success_rate"] == 1.0
    assert row["parsing_coverage"] == 0.5
    assert row["peak_memory_mb"] == 12.3


def test_recompute_gate_skips_datasets_without_roles(tmp_path):
    from paper_auditor.checks.recompute import run_recompute_checks
    from paper_auditor.schema import Chunk, Claim

    folder = tmp_path / "paper"
    (folder / "data").mkdir(parents=True)
    (folder / "data" / "broken.xlsx").write_bytes(b"not a workbook")
    claim = Claim(id="C1", statement="A result was reported in the paper text.")
    checks, indexed = run_recompute_checks(
        [claim], [Chunk(id="d:p1:c1", paper_id="d", kind="text", text="result reported")],
        folder, files=[{"path": "data/broken.xlsx", "size": 5, "category": "data"}])
    assert checks == [] and indexed == {}


def test_price_free_tier_is_zero_and_paid_equivalent_computes(tmp_path, monkeypatch):
    import json as _json

    import paper_auditor.llm as llm_mod

    pricing = tmp_path / "pricing.json"
    pricing.write_text(_json.dumps({
        "gemini-3.5-flash-lite": {"input": 0.30, "cached": 0.03, "output": 2.50,
                                  "free_tier": True},
        "gemini-3.5-flash": {"input": 1.50, "cached": 0.15, "output": 9.00,
                             "free_tier": False}}), encoding="utf-8")
    monkeypatch.setattr(llm_mod, "PRICING_PATH", pricing)
    usage = {"tokens_in": 1_000_000, "tokens_cached": 0, "tokens_out": 1_000_000}
    assert llm_mod._price("gemini-3.5-flash-lite", usage) == "0.000000 (free tier)"
    assert llm_mod._price("gemini-3.5-flash", usage) == "10.500000"
    assert llm_mod._zero_cost("gemini-3.5-flash-lite") == "0.000000 (free tier)"
    assert llm_mod._price("missing-model", usage) == "unknown"


def test_retrieve_cache_returns_identical_context():
    chunks = [Chunk(id=f"demo:p{i}:c1", paper_id="demo", kind="text",
                    text=f"The alpha result number {i} was reported in section {i}.",
                    page=i, section="Results") for i in range(1, 6)]
    claim = Claim(id="C1", statement="The alpha result was reported.")
    first, _ = retrieve(claim, chunks, 6000)
    second, _ = retrieve(claim, chunks, 6000)  # served by the corpus cache
    assert first == second
