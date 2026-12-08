"""Judge post-processing: code verification wins over the model's verdict."""
from __future__ import annotations

import json
from types import SimpleNamespace

from paper_auditor.config import Config
from paper_auditor.judge import apply_judgements, judge
from paper_auditor.llm import LLM
from paper_auditor.schema import Chunk, Citation, Claim, RubricLabel, Verdict


class FakeStrong:
    def __init__(self, reply):
        self.reply = reply

    async def complete(self, *, model, system, user, schema, timeout_s):
        usage = SimpleNamespace(prompt_token_count=20, candidates_token_count=10,
                                cached_content_token_count=0)
        return self.reply, SimpleNamespace(usage_metadata=usage)


def _chunk() -> Chunk:
    return Chunk(id="demo:p1:sresults:c1", paper_id="demo", kind="text",
                 text="The score predicted diabetes (HR 1.12, 95% CI 1.05-1.20, p = 0.01).",
                 page=1, section="Results")


def _claim(chunk: Chunk) -> Claim:
    return Claim(id="C1", statement="The score predicted diabetes.",
                 source_chunk_ids=[chunk.id],
                 citations=[Citation(chunk_id=chunk.id, quote="score predicted diabetes")])


def _reply(**changes) -> str:
    item = {"id": "C1", "verdict": "Supported", "confidence": "high",
            "rationale": "The chunk reports the result.",
            "citations": [{"chunk_id": "demo:p1:sresults:c1",
                           "quote": "score predicted diabetes"}]}
    item.update(changes)
    return json.dumps({"claims": [item]})


def _run(tmp_path, reply):
    chunk = _chunk()
    cfg = Config(api_key="key", model_fast="fast", model_strong="strong",
                 cache_dir=tmp_path / "cache")
    client = LLM(cfg, client_factory=lambda: FakeStrong(reply))
    return chunk, client, judge([_claim(chunk)], [chunk], client)


def test_judge_invented_citation_downgrades(tmp_path):
    chunk, client, (result, reason) = _run(
        tmp_path, _reply(citations=[{"chunk_id": "demo:p9:sfake:c1",
                                     "quote": "invented supporting text"}]))
    assert reason == ""
    assert result["C1"]["verdict"] is Verdict.cannot
    assert result["C1"]["rubric_label"] is RubricLabel.cannot
    assert "citations failed verification" in result["C1"]["reasoning"]
    assert client.citation_rejects == 1
    assert result["C1"]["citations"] == []


def test_confidence_cap_without_reanalysis(tmp_path):
    _, _, (result, _) = _run(tmp_path, _reply())
    assert result["C1"]["verdict"] is Verdict.supported
    assert result["C1"]["confidence"] == "medium"
    assert result["C1"]["rubric_label"] is RubricLabel.verified


def test_partial_verdict_rubric_needs_contradicted_subpart(tmp_path):
    _, _, (result, _) = _run(tmp_path, _reply(
        verdict="Partially supported", sub_findings=[]))
    assert result["C1"]["rubric_label"] is RubricLabel.cannot
    _, _, (with_sub, _) = _run(tmp_path / "second", _reply(
        verdict="Partially supported", sub_findings=[{
            "text": "The confidence interval is inconsistent.", "contradicted": True,
            "citations": [{"chunk_id": "demo:p1:sresults:c1",
                           "quote": "95% CI 1.05-1.20"}]}]))
    assert with_sub["C1"]["rubric_label"] is RubricLabel.contradicted


def test_judge_maps_provider_id_variants(tmp_path):
    _, _, (result, _) = _run(tmp_path, _reply(id="claim_1"))
    assert "C1" in result
    assert result["C1"]["verdict"] is Verdict.supported


def test_apply_judgements_uses_verified_rubric(tmp_path):
    chunk = _chunk()
    claim = _claim(chunk)
    _, client, (result, _) = _run(tmp_path, _reply())
    applied = apply_judgements([claim], result, "gemini")
    assert applied == 1
    assert claim.verdict is Verdict.supported
    assert claim.rubric_label is RubricLabel.verified
    assert claim.confidence == "medium"
    assert claim.evaluation.value == "Evaluated"
