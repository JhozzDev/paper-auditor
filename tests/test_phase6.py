"""Phase 6: gap taxonomy/dedup, causal-language flag, guardrails, collection."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

from paper_auditor.collection import build_collection_report
from paper_auditor.config import Config
from paper_auditor.gaps import (assess_gaps, build_gaps, dedupe_gaps,
                                methodology_flags, questions_for_authors)
from paper_auditor.llm import LLM
from paper_auditor.schema import (Check, CheckStatus, Citation, Claim, Dossier,
                                  EvaluationStatus, Gap, GapKind, Recommendation,
                                  Verdict)


def _claim(cid="C1", verdict=Verdict.cannot, evaluated=True, kind=""):
    return Claim(id=cid, statement="The score predicted the outcome strongly.",
                 verdict=verdict, claim_kind=kind,
                 evaluation=(EvaluationStatus.evaluated if evaluated
                             else EvaluationStatus.not_evaluated),
                 citations=[Citation(chunk_id="demo:p1:c1", quote="score predicted")])


def test_build_gaps_categorizes_and_links_unverified():
    failed = Check(name="percent_vs_count", status=CheckStatus.failed, scope="verification",
                   detail="numbers differ", citations=[Citation(chunk_id="d:p1:c1", quote="q1")])
    gaps = build_gaps([failed], ["analysis code or scripts", "data files (none found)"], [_claim()])
    by_text = {gap.text.split(":")[0]: gap for gap in gaps}
    assert gaps[0].category == "numerical_inconsistency"
    cats = {gap.category for gap in gaps}
    assert {"missing_code", "missing_supplementary", "unverified_claim"} <= cats
    unverified = next(g for g in gaps if g.category == "unverified_claim")
    assert unverified.claim_ids == ["C1"]


def test_dedupe_merges_near_duplicates_keeps_unrelated():
    a = Gap(kind=GapKind.documented, category="numerical_inconsistency",
            text="percent_vs_count: n=10 N=100 x=9 expected 10",
            citations=[Citation(chunk_id="d:p1:c1", quote="q1")], claim_ids=["C1"])
    b = Gap(kind=GapKind.documented, category="numerical_inconsistency",
            text="percent_vs_count: n=10 N=100 x=9 expected 10.",
            citations=[Citation(chunk_id="d:p1:c2", quote="q2")], claim_ids=["C2"])
    c = Gap(kind=GapKind.missing, category="missing_code", text="analysis code was not supplied")
    merged = dedupe_gaps([a, b, c])
    assert len(merged) == 2
    assert merged[0].claim_ids == ["C1", "C2"]
    assert len(merged[0].citations) == 2


def test_questions_skip_parsing_and_are_specific():
    gaps = [Gap(kind=GapKind.missing, category="parsing_limitation",
                text="Parsing limitation: bad.xlsx"),
            Gap(kind=GapKind.documented, category="numerical_inconsistency",
                text="percent_vs_count: x=9 expected 10", claim_ids=["C3"])]
    questions = questions_for_authors(gaps)
    assert len(questions) == 1
    assert "C3" in questions[0] and "Which reported value is correct" in questions[0]


def test_causal_language_without_design_is_flagged():
    claim = _claim(verdict=Verdict.supported, kind="causal")
    flags = methodology_flags([claim], ["The exposure caused the outcome via biology."])
    assert len(flags) == 1 and flags[0].category == "methodological"
    assert flags[0].claim_ids == ["C1"]
    ok = methodology_flags([claim], ["In a randomized placebo controlled trial, patients..."])
    assert ok == []


def test_minor_recommendation_survives_missing_justification():
    claim = _claim(verdict=Verdict.supported)
    dossier = Dossier(paper_id="demo", title="Demo", summary="Short summary.",
                      claims=[claim], recommendation=Recommendation.minor,
                      confidence="medium", justification=[])
    assert dossier.recommendation is Recommendation.minor
    assert dossier.confidence == "low"


class FakeStrong:
    def __init__(self, reply):
        self.reply = reply

    async def complete(self, *, model, system, user, schema, timeout_s):
        usage = SimpleNamespace(prompt_token_count=10, candidates_token_count=5,
                                cached_content_token_count=0)
        return self.reply, SimpleNamespace(usage_metadata=usage)


def test_major_without_documented_problems_caps_at_minor(tmp_path):
    from paper_auditor.schema import Chunk

    chunk = Chunk(id="demo:p1:c1", paper_id="demo", kind="text",
                  text="The score predicted the outcome strongly.", page=1, section="Results")
    reply = json.dumps({
        "documented_problems": [], "missing_information": [{"text": "analysis code"}],
        "questions": [],
        "recommendation": {"label": "Major revision", "confidence": "medium",
                           "justification": "Code missing.",
                           "citations": [{"chunk_id": chunk.id,
                                          "quote": "score predicted"}]},
        "summary": "All claims supported; code absent."})
    cfg = Config(api_key="k", model_fast="f", model_strong="s",
                 cache_dir=tmp_path / "cache")
    result = assess_gaps([_claim(verdict=Verdict.supported)], [], {"missing": []}, [],
                         [chunk], LLM(cfg, client_factory=lambda: FakeStrong(reply)), "en")
    assert result.recommendation is Recommendation.minor


def _dossier(pid, statement, verdict, identifier):
    claim = _claim(verdict=verdict, kind="effect")
    claim.statement = statement
    claim.citations = [Citation(chunk_id=f"{pid}:p1:c1", quote="evidence quote")]
    return Dossier(paper_id=pid, title=pid, summary="Summary.", claims=[claim],
                   identifiers=[identifier] if identifier else [],
                   recommendation=Recommendation.minor, confidence="low",
                   justification=claim.citations)


def test_collection_shared_dataset_and_potential_conflict():
    a = _dossier("paper-a", "The treatment reduced mortality substantially in adults",
                 Verdict.supported, "GSE12345")
    b = _dossier("paper-b", "The treatment reduced mortality substantially in adults",
                 Verdict.not_supported, "GSE12345")
    report = build_collection_report([a, b])
    assert report["shared_datasets"][0]["identifier"] == "GSE12345"
    assert len(report["conflicting_findings"]) == 1
    assert "comparability" in report["conflicting_findings"][0]["note"]


def test_collection_no_evidence_no_relationship():
    a = _dossier("paper-a", "Alpha finding about rainfall patterns in coastal regions",
                 Verdict.supported, "GSE11111")
    b = _dossier("paper-b", "Beta result concerning protein folding in yeast cells entirely",
                 Verdict.supported, "GSE22222")
    report = build_collection_report([a, b])
    assert report["shared_datasets"] == []
    assert report["conflicting_findings"] == []
