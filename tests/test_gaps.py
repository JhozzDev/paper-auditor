"""Gap assessment: strong LLM output is code-checked before it reaches the dossier."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

from paper_auditor.config import Config
from paper_auditor.gaps import assess_gaps
from paper_auditor.llm import LLM
from paper_auditor.schema import (Check, CheckStatus, Chunk, Citation, Claim, GapKind,
                                  Recommendation, Verdict)


class FakeStrong:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    async def complete(self, *, model, system, user, schema, timeout_s):
        self.calls += 1
        usage = SimpleNamespace(prompt_token_count=20, candidates_token_count=10,
                                cached_content_token_count=0)
        return self.replies.pop(0), SimpleNamespace(usage_metadata=usage)


def _chunk() -> Chunk:
    return Chunk(id="demo:p1:sresults:c1", paper_id="demo", kind="text",
                 text="The score predicted diabetes (HR 1.12, 95% CI 1.05-1.20, p = 0.01).",
                 page=1, section="Results")


def _claim(chunk: Chunk, verdict=Verdict.cannot) -> Claim:
    return Claim(id="C1", statement="The score predicted diabetes.", verdict=verdict,
                 citations=[Citation(chunk_id=chunk.id, quote="score predicted diabetes")])


def _report(**changes) -> str:
    report = {
        "documented_problems": [], "missing_information": [], "questions": [],
        "recommendation": {"label": "Minor revision", "confidence": "medium",
                           "justification": "Limited evidence.", "citations": []},
        "summary": "A short summary.",
    }
    report.update(changes)
    return json.dumps(report)


def _run(tmp_path, fake, claims, chunks, lang="en"):
    cfg = Config(api_key="key", model_fast="fast", model_strong="strong",
                 cache_dir=tmp_path / "cache")
    return assess_gaps(claims, [], {"missing": []}, [], chunks,
                       LLM(cfg, client_factory=lambda: fake), lang)


def test_gaps_reject_requires_verified_evidence(tmp_path):
    chunk = _chunk()
    reply = _report(recommendation={"label": "Reject", "confidence": "high",
                                    "justification": "No evidence at all.", "citations": []})
    result = _run(tmp_path, FakeStrong([reply]), [_claim(chunk)], [chunk])
    assert result.recommendation is Recommendation.major
    assert result.confidence == "medium"
    assert result.justification == []


def test_gaps_documented_problems_drop_invalid_citations(tmp_path):
    chunk = _chunk()
    reply = _report(documented_problems=[
        {"text": "Invented problem", "citations": [
            {"chunk_id": "demo:p9:sfake:c1", "quote": "no such quote"}]},
        {"text": "Verified problem", "citations": [
            {"chunk_id": chunk.id, "quote": "score predicted diabetes"}]},
    ])
    result = _run(tmp_path, FakeStrong([reply]), [_claim(chunk)], [chunk])
    documented = [gap for gap in result.gaps if gap.kind is GapKind.documented]
    assert len(documented) == 1
    assert documented[0].text == "Verified problem"
    assert result.dropped_citations >= 1


def test_gaps_summary_retry_and_truncate(tmp_path):
    chunk = _chunk()
    long_summary = " ".join(["claim"] * 200)
    first = _report(summary=long_summary)
    second = _report(summary="A concise summary.")
    fake = FakeStrong([first, second])
    result = _run(tmp_path, fake, [_claim(chunk)], [chunk])
    assert fake.calls == 2
    assert len(result.summary.split()) <= 150
    assert result.summary == "A concise summary."


def test_gaps_majority_cannot_caps_confidence(tmp_path):
    chunk = _chunk()
    claims = [_claim(chunk, Verdict.supported), _claim(chunk), _claim(chunk)]
    reply = _report(recommendation={
        "label": "Minor revision", "confidence": "high", "justification": "Evidence.",
        "citations": [{"chunk_id": chunk.id, "quote": "score predicted diabetes"}]})
    result = _run(tmp_path, FakeStrong([reply]), claims, [chunk])
    assert result.confidence == "low"
    assert len(result.justification) == 1


def test_confidence_never_high_without_recompute(tmp_path):
    chunk = _chunk()
    reply = _report(recommendation={
        "label": "Minor revision", "confidence": "high", "justification": "Evidence.",
        "citations": [{"chunk_id": chunk.id, "quote": "score predicted diabetes"}]})
    result = _run(tmp_path, FakeStrong([reply]), [_claim(chunk, Verdict.supported)], [chunk])
    assert result.confidence != "high"
    assert result.confidence == "medium"


def test_all_supported_without_recompute_not_accept_high(tmp_path):
    chunk = _chunk()
    claims = [_claim(chunk, Verdict.supported), _claim(chunk, Verdict.supported)]
    claims[1].id = "C2"
    reply = _report(recommendation={"label": "Accept", "confidence": "high",
                                    "justification": "All supported.", "citations": []})
    result = _run(tmp_path, FakeStrong([reply]), claims, [chunk])
    assert result.recommendation is Recommendation.minor
    assert result.confidence != "high"


def test_summary_matches_recommendation(tmp_path):
    chunk = _chunk()
    reply = _report(summary="The evidence supports Accept for this paper.",
                    recommendation={"label": "Accept", "confidence": "high",
                                    "justification": "Unsupported call.", "citations": []})
    result = _run(tmp_path, FakeStrong([reply]), [_claim(chunk, Verdict.supported)], [chunk])
    assert result.recommendation is Recommendation.minor
    assert "Accept" not in result.summary
    assert "Minor revision" in result.summary


def test_gaps_failure_returns_none(tmp_path):
    class Broken:
        async def complete(self, **kwargs):
            raise RuntimeError("offline")

    result = _run(tmp_path, Broken(), [_claim(_chunk())], [_chunk()])
    assert result is None
