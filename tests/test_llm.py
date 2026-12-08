"""LLM layer tests with mocked adapters: no provider SDK network call."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from paper_auditor import judge as judge_module
from paper_auditor import llm as llm_module
from paper_auditor.claims import extract_claims
from paper_auditor.retrieve import retrieve
from paper_auditor.config import Config
from paper_auditor.llm import LLM, RateLimiter, write_run_stats
from paper_auditor.schema import Chunk, Citation, Claim, EvaluationStatus, Verdict
from review import run_review


class Answer(BaseModel):
    value: str


def _cfg(tmp_path, **overrides) -> Config:
    values = dict(api_key="key", model_fast="fast-model", model_strong="strong-model",
                  cache_dir=tmp_path / "cache")
    values.update(overrides)
    return Config(**values)


def _response(provider: str, text: str):
    if provider == "gemini":
        usage = SimpleNamespace(prompt_token_count=10, candidates_token_count=5,
                                cached_content_token_count=0)
        return SimpleNamespace(usage_metadata=usage)
    details = SimpleNamespace(cached_tokens=0)
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5,
                            prompt_tokens_details=details)
    return SimpleNamespace(usage=usage)


class FakeClient:
    def __init__(self, texts=None, fail=None):
        self.texts = list(texts or [])
        self.fail = fail
        self.calls: list[dict] = []

    async def complete(self, *, model, system, user, schema, timeout_s):
        self.calls.append({"model": model, "system": system, "user": user, "schema": schema})
        if self.fail:
            raise self.fail
        return self.texts.pop(0), _response("gemini", "")


def _paper(tmp_path):
    folder = tmp_path / "LLM Paper"
    folder.mkdir()
    (folder / "README.md").write_text(
        "# LLM paper\n\nThe treatment reduced the primary endpoint by 20% "
        "(p = 0.01, n = 80).\n", encoding="utf-8")
    return folder


def test_cache_hit(tmp_path):
    fake = FakeClient(['{"value":"ok"}'])
    client = LLM(_cfg(tmp_path), client_factory=lambda: fake)

    async def run():
        first = await client.call_json("fast", "system", "same input", Answer)
        second = await client.call_json("fast", "system", "same input", Answer)
        return first, second

    (first, first_reason), (second, second_reason) = asyncio.run(run())
    assert first_reason == second_reason == ""
    assert first.value == second.value == "ok"
    assert len(fake.calls) == 1
    assert client.telemetry[0].cache_hit is False
    assert client.telemetry[1].cache_hit is True


def test_missing_env_vars(tmp_path, monkeypatch):
    for name in ("PROVIDER", "GEMINI_API_KEY", "OPENAI_API_KEY", "MODEL_FAST", "MODEL_STRONG"):
        monkeypatch.delenv(name, raising=False)
    cfg = Config.load()
    assert cfg.llm_issues()
    assert "missing GEMINI_API_KEY" in cfg.llm_issues()
    out_dir = tmp_path / "out"
    dossier, _ = run_review(_paper(tmp_path), out_dir=out_dir,
                            cfg=Config(out_dir=out_dir))
    assert any("LLM judge disabled" in item for item in dossier.limitations)
    assert all(claim.verdict is Verdict.cannot for claim in dossier.claims)
    stats = json.loads((out_dir / dossier.paper_id / "run_stats.json").read_text(encoding="utf-8"))
    assert stats["calls"] == 0


def test_llm_failure_degrades_gracefully(tmp_path, monkeypatch):
    async def no_sleep(_delay):
        return None

    failing = LLM(_cfg(tmp_path), client_factory=lambda: FakeClient(fail=RuntimeError("429 busy")),
                  sleep_fn=no_sleep)
    obj, reason = asyncio.run(
        failing.call_json("fast", "system", "input", Answer))
    assert obj is None and "429" in reason
    assert failing.telemetry[0].status_429 == 4
    assert failing.telemetry[0].retries == 3

    review_llm = LLM(_cfg(tmp_path),
                     client_factory=lambda: FakeClient(fail=RuntimeError("429 busy")),
                     sleep_fn=no_sleep)
    monkeypatch.setattr("review.LLM", lambda cfg: review_llm)
    out_dir = tmp_path / "out"
    dossier, _ = run_review(_paper(tmp_path), out_dir=out_dir, cfg=_cfg(tmp_path))
    assert any("LLM judge unavailable" in item for item in dossier.limitations)
    assert all(claim.verdict is Verdict.cannot for claim in dossier.claims)
    stats = write_run_stats(review_llm, out_dir / dossier.paper_id, "429 busy")
    assert json.loads(stats.read_text(encoding="utf-8"))["status_429"] >= 4


def test_json_repair_retry(tmp_path):
    fake = FakeClient(["not json", '{"value":"fixed"}'])
    client = LLM(_cfg(tmp_path), client_factory=lambda: fake)
    obj, reason = asyncio.run(
        client.call_json("fast", "system", "payload", Answer))
    assert reason == ""
    assert obj.value == "fixed"
    assert len(fake.calls) == 2
    assert "previous response was invalid" in fake.calls[1]["user"]


def test_rate_limiter_respects_rpm():
    clock = [1000.0]

    async def advance(delay):
        clock[0] += delay

    limiter = RateLimiter(rpm=1, now_fn=lambda: clock[0], sleep_fn=advance)

    async def run():
        first = await limiter.acquire(10)
        second = await limiter.acquire(10)
        return first, second

    assert asyncio.run(run()) == ("", "")
    assert clock[0] >= 1060


def test_daily_quota_stops_calls(tmp_path):
    fake = FakeClient(['{"value":"one"}', '{"value":"two"}'])
    client = LLM(_cfg(tmp_path, rpd_limit=1), client_factory=lambda: fake)

    async def run():
        first = await client.call_json("fast", "system", "one", Answer)
        second = await client.call_json("fast", "system", "two", Answer)
        return first, second

    (first, _), (second, reason) = asyncio.run(run())
    assert first.value == "one"
    assert second is None and reason == "daily quota reached"
    assert len(fake.calls) == 1


def test_provider_switch(monkeypatch, tmp_path):
    class DummyGemini:
        name = "gemini"

        def __init__(self, *args):
            pass

    class DummyOpenAI:
        name = "openai"

        def __init__(self, *args):
            pass

    monkeypatch.setattr(llm_module, "GeminiClient", DummyGemini)
    monkeypatch.setattr(llm_module, "OpenAIClient", DummyOpenAI)
    monkeypatch.setenv("PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("MODEL_FAST", "f")
    monkeypatch.setenv("MODEL_STRONG", "s")

    cfg = Config.load()
    assert cfg.provider == "openai" and cfg.api_key == "sk-test"
    assert cfg.llm_issues() == []
    assert isinstance(LLM(cfg)._default_client(), DummyOpenAI)
    monkeypatch.setenv("PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "g-key")
    assert isinstance(LLM(Config.load())._default_client(), DummyGemini)


def test_context_budget_truncates_and_records():
    chunk = Chunk(id="demo:p1:sresults:c1", paper_id="demo", kind="text",
                  text="x" * 2000, page=1, section="Results")
    claim = Claim(id="C1", statement="A long finding.",
                  source_chunk_ids=[chunk.id],
                  citations=[Citation(chunk_id=chunk.id, quote="x" * 50)])
    context, usage = retrieve(claim, [chunk], 100)
    assert usage["tokens"] <= 100
    assert len(usage["truncated"]) >= 1
    assert len(context) < 2000


def test_judge_records_per_claim_budget(tmp_path):
    chunk = Chunk(id="demo:p1:sresults:c1", paper_id="demo", kind="text",
                  text="x" * 2000, page=1, section="Results")
    claim = Claim(id="C1", statement="A long finding.",
                  source_chunk_ids=[chunk.id],
                  citations=[Citation(chunk_id=chunk.id, quote="x" * 50)])
    reply = json.dumps({"claims": [{
        "id": "C1", "verdict": "Supported", "confidence": "high", "rationale": "ok",
        "citations": [{"chunk_id": chunk.id, "quote": "x" * 50}]}]})
    fake = FakeClient([reply])
    client = LLM(_cfg(tmp_path, context_token_budget=400), client_factory=lambda: fake)
    result, reason = judge_module.judge([claim], [chunk], client)
    assert reason == "" and "C1" in result
    assert client.context_usage[0]["tokens"] <= 400
    assert len(client.context_usage[0]["truncated"]) > 0
    assert client.context_usage[0]["call_estimate_tokens"] <= 400
    assert client.telemetry[0].tokens_in_estimate <= 400
    assert len(fake.calls) == 1


def test_context_budget_from_env(monkeypatch):
    monkeypatch.setenv("CONTEXT_TOKEN_BUDGET", "1234")
    assert Config.load().context_token_budget == 1234
    monkeypatch.setenv("CONTEXT_TOKEN_BUDGET", "bad")
    assert Config.load().context_token_budget == 6000


def _claim_chunk() -> Chunk:
    return Chunk(id="demo:p1:sabstract:c1", paper_id="demo", kind="text",
                 text="The treatment reduced risk by 20% (p = 0.01, n = 80).",
                 page=1, section="Abstract")


def _claim_reply() -> dict:
    return {"claims": [
        {"id": "C1", "text": "The treatment reduced risk by 20%.", "type": "effect",
         "source_chunk_ids": ["demo:p1:sabstract:c1"], "quote": "reduced risk by 20%",
         "reported_values": [{"role": "percent", "value": "20", "unit": "%",
                              "context": "risk"}]},
        {"id": "C2", "text": "An invented claim from a missing source.", "type": "other",
         "source_chunk_ids": ["demo:p9:sfake:c1"], "quote": "invented evidence here",
         "reported_values": []},
        {"id": "C3", "text": "A valid source with a fabricated quotation.", "type": "other",
         "source_chunk_ids": ["demo:p1:sabstract:c1"],
         "quote": "fabricated sentence not in the source", "reported_values": []},
    ]}


def test_claims_drop_invented_source(tmp_path):
    chunk = _claim_chunk()
    fake = FakeClient([json.dumps(_claim_reply())])
    stats = {}
    claims = extract_claims([chunk], LLM(_cfg(tmp_path), client_factory=lambda: fake),
                            stats=stats)
    assert len(claims) == 1
    assert claims[0].id == "C1"
    assert claims[0].source_chunk_ids == [chunk.id]
    assert claims[0].claim_kind == "effect"
    assert claims[0].values[0].role == "percent"
    assert claims[0].reported_values == ["20"]
    reasons = [item["reason"] for item in stats["claims_dropped"]]
    assert reasons == ["unknown chunk_id", "quote not found"]
    assert stats["context"]["budget"] == 6000


def test_claims_fallback_on_llm_failure(tmp_path):
    async def no_sleep(_delay):
        return None

    fake = FakeClient(fail=RuntimeError("offline"))
    stats = {}
    claims = extract_claims(
        [_claim_chunk()],
        LLM(_cfg(tmp_path), client_factory=lambda: fake, sleep_fn=no_sleep), stats=stats)
    assert claims
    assert all(claim.verdict is Verdict.cannot for claim in claims)
    assert all(claim.evaluation is EvaluationStatus.not_evaluated for claim in claims)
    assert "llm_claims_error" in stats


def test_judgement_batch_coerces_provider_shapes():
    batch = judge_module.JudgementBatch.model_validate({"claims": {
        "id": "C1", "verdict": "supported", "confidence": "High", "rationale": "ok",
        "citations": '[{"chunk_id":"demo:p1:sresults:c1",'
                     '"quote":"score predicted diabetes"}]'}})
    assert batch.claims[0].verdict == "Supported"
    assert batch.claims[0].confidence == "high"
    assert batch.claims[0].citations[0].chunk_id == "demo:p1:sresults:c1"


def test_simplified_schema_has_no_refs_or_unions():
    schema = llm_module.simplified_schema(judge_module.JudgementBatch, strict=True)
    dumped = json.dumps(schema)
    assert "$ref" not in dumped and "anyOf" not in dumped
    assert schema["properties"]["claims"]["items"]["properties"]["citations"]
