"""LLM layer: common async interface, provider adapters, cache, limits, telemetry.

Provider SDKs are imported lazily inside the adapter classes; nothing else in
the project imports them. A failed call never raises into the audit pipeline.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import random
import re
import time
from collections import deque
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from .config import Config

REPO_ROOT = Path(__file__).resolve().parent.parent
PRICING_PATH = REPO_ROOT / "pricing.json"
MAX_TRANSPORT_ATTEMPTS = 4
MAX_PARSE_ATTEMPTS = 2  # one repair retry
OCR_PROMPT = (
    "Transcribe this page of a scientific paper exactly as printed, preserving numbers, "
    "symbols, table rows and figure captions. Do not summarize, correct or add anything. "
    "Return plain text only."
)


def simplified_schema(model: type[BaseModel], strict: bool = False) -> dict[str, Any]:
    """Inline refs, drop unions; every nested field keeps its real type."""
    raw = model.model_json_schema()
    defs = raw.get("$defs", {})

    def walk(node: dict, depth: int, seen: frozenset) -> dict:
        if depth > 12:
            return {"type": "string"}
        if "$ref" in node:
            ref = node["$ref"].rsplit("/", 1)[-1]
            if ref not in defs or ref in seen:  # unknown or recursive ref
                return {"type": "string"}
            return walk(defs[ref], depth, seen | {ref})  # a $ref is not a new level
        if len(node.get("allOf", [])) == 1:
            return walk(node["allOf"][0], depth, seen)
        if "anyOf" in node or "oneOf" in node:
            choices = [part for part in node.get("anyOf") or node.get("oneOf") or []
                       if part.get("type") != "null"]
            return walk(choices[0], depth, seen) if choices else {"type": "string"}
        out: dict[str, Any] = {key: node[key] for key in
                               ("type", "description", "enum") if key in node}
        if node.get("type") == "object" or "properties" in node:
            props = node.get("properties", {})
            out["type"] = "object"
            out["properties"] = {name: walk(value, depth + 1, seen)
                                 for name, value in props.items()}
            out["required"] = list(props)  # strict JSON schema needs every field required
            if strict:
                out["additionalProperties"] = False
        if node.get("type") == "array" or "items" in node:
            out["type"] = "array"
            out["items"] = walk(node.get("items", {"type": "string"}), depth + 1, seen)
        return out

    return walk(raw, 0, frozenset())


def estimate_tokens(text: str) -> int:
    """Local planning estimate only; real usage comes from the provider response."""
    return max(1, (len(text) + 3) // 4)


def coerce_to_schema(value: Any, schema: dict) -> Any:
    """Repair common provider quirks: list sent as string, object sent as JSON string."""
    kind = schema.get("type")
    if kind == "array":
        if isinstance(value, str):
            text = value.strip()
            if not text:
                value = []
            elif text.startswith("["):
                try:
                    value = json.loads(text)
                except ValueError:
                    value = [p.strip().strip("'\"") for p in text.strip("[]").split(",")
                             if p.strip()]
            else:
                value = [text]
        elif value is None:
            value = []
        elif isinstance(value, dict):
            value = [value]
        if isinstance(value, list):
            return [coerce_to_schema(item, schema.get("items", {})) for item in value]
        return value
    if kind == "object":
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except ValueError:
                return value
        if isinstance(value, dict):
            props = schema.get("properties", {})
            return {key: coerce_to_schema(item, props[key]) if key in props else item
                    for key, item in value.items()}
    return value


def coerce_citation_list(value: Any) -> list[dict]:
    """Return [{chunk_id, quote}]; never raises. Items without chunk_id are dropped,
    items without quote keep quote='' and are rejected later by verify_citations."""
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        try:
            value = json.loads(text)
        except ValueError:
            value = [p.strip().strip("'\"") for p in text.strip("[]").split(",") if p.strip()]
    if isinstance(value, dict):
        value = [value]
    out: list[dict] = []
    for item in value if isinstance(value, list) else []:
        if isinstance(item, str):
            item = {"chunk_id": item.strip().strip("'\""), "quote": ""}
        if isinstance(item, dict) and str(item.get("chunk_id", "")).strip():
            out.append({"chunk_id": str(item["chunk_id"]).strip(),
                        "quote": str(item.get("quote") or "")})
    return out


def _usage(value: Any, provider: str) -> dict[str, int]:
    usage = getattr(value, "usage_metadata", None) or getattr(value, "usage", None) or {}
    if isinstance(usage, BaseModel):
        usage = usage.model_dump()
    if not isinstance(usage, dict):
        usage = {}
    if provider == "gemini":
        return {
            "tokens_in": int(usage.get("prompt_token_count") or 0),
            "tokens_out": int(usage.get("candidates_token_count") or 0),
            "tokens_cached": int(usage.get("cached_content_token_count") or 0),
        }
    details = usage.get("prompt_tokens_details") or {}
    if isinstance(details, BaseModel):
        details = details.model_dump()
    return {
        "tokens_in": int(usage.get("prompt_tokens") or 0),
        "tokens_out": int(usage.get("completion_tokens") or 0),
        "tokens_cached": int((details or {}).get("cached_tokens") or 0),
    }


def _price(model: str, usage: dict[str, int]) -> str:
    try:
        prices = json.loads(PRICING_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "unknown"
    entry = prices.get(model)
    if not isinstance(entry, dict):
        return "unknown"
    if entry.get("free_tier"):
        return "0.000000 (free tier)"  # incurred cost on the free tier is zero
    try:
        amount = (float(entry["input"]) * usage.get("tokens_in", 0)
                  + float(entry.get("cached", 0)) * usage.get("tokens_cached", 0)
                  + float(entry["output"]) * usage.get("tokens_out", 0)) / 1_000_000
    except (KeyError, TypeError, ValueError):
        return "unknown"
    return f"{amount:.6f}"


def _zero_cost(model: str) -> str:
    """Cost of a failed call with a known model: zero tokens were consumed."""
    return _price(model, {"tokens_in": 0, "tokens_cached": 0, "tokens_out": 0})


def _status(exc: Exception) -> int | str | None:
    code = (getattr(exc, "status_code", None) or getattr(exc, "code", None)
            or getattr(exc, "status", None))
    if isinstance(code, int):
        return code
    text = str(exc)
    if "429" in text:
        return 429
    if re.search(r"\b5\d\d\b", text):
        return int(re.search(r"\b5\d\d\b", text).group(0))  # type: ignore[union-attr]
    if "timeout" in text.lower() or "timed out" in text.lower():
        return "timeout"
    return None


def _retry_after(exc: Exception) -> float | None:
    raw = getattr(exc, "retry_after", None)
    if raw is None:
        headers = getattr(getattr(exc, "response", None), "headers", None) or {}
        try:
            raw = headers.get("retry-after") or headers.get("Retry-After")
        except AttributeError:
            raw = None
    if raw is None:
        match = re.search(r"retry(?:Delay)?['\"]?\s*:?\s*['\"]?(?:in\s+)?(\d+(?:\.\d+)?)\s*s",
                          str(exc), re.I)
        raw = match.group(1) if match else None
    try:
        return max(0.0, min(60.0, float(raw)))
    except (TypeError, ValueError):
        return None


class GeminiClient:
    """Official google-genai SDK; no SDK import until a real call is made."""

    name = "gemini"

    def __init__(self, api_key: str, timeout_s: float):
        self.api_key = api_key
        self.timeout_s = timeout_s

    async def complete(self, model: str, system: str, user: str,
                       schema: dict, timeout_s: float) -> tuple[str | None, Any]:
        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=self.api_key,
            http_options=types.HttpOptions(timeout=int(timeout_s * 1000)),
        )
        response = await client.aio.models.generate_content(
            model=model,
            contents=user,
            config=types.GenerateContentConfig(
                system_instruction=system,
                response_mime_type="application/json",
                response_json_schema=schema,
            ),
        )
        return response.text, response

    async def ocr(self, model: str, png_bytes: bytes, prompt: str,
                  timeout_s: float) -> tuple[str | None, Any]:
        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=self.api_key,
            http_options=types.HttpOptions(timeout=int(timeout_s * 1000)),
        )
        image = types.Part.from_bytes(data=png_bytes, mime_type="image/png")
        response = await client.aio.models.generate_content(
            model=model, contents=[image, prompt])
        return response.text, response


class OpenAIClient:
    """Official openai SDK; no SDK import until a real call is made."""

    name = "openai"

    def __init__(self, api_key: str, timeout_s: float):
        self.api_key = api_key
        self.timeout_s = timeout_s

    async def complete(self, model: str, system: str, user: str,
                       schema: dict, timeout_s: float) -> tuple[str | None, Any]:
        from openai import AsyncOpenAI

        client = AsyncOpenAI(api_key=self.api_key, timeout=timeout_s, max_retries=0)
        response = await client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
            response_format={"type": "json_schema", "json_schema": {
                "name": "structured_output", "strict": True, "schema": schema}},
        )
        return response.choices[0].message.content, response

    async def ocr(self, model: str, png_bytes: bytes, prompt: str,
                  timeout_s: float) -> tuple[str | None, Any]:
        import base64

        from openai import AsyncOpenAI

        client = AsyncOpenAI(api_key=self.api_key, timeout=timeout_s, max_retries=0)
        url = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")
        response = await client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": url}},
            ]}],
        )
        return response.choices[0].message.content, response


class RateLimiter:
    """Local token bucket for RPM/TPM plus a daily request counter for RPD."""

    def __init__(self, rpm: int | None = None, tpm: int | None = None,
                 rpd: int | None = None, now_fn=time.monotonic, sleep_fn=asyncio.sleep):
        self.rpm, self.tpm, self.rpd = rpm, tpm, rpd
        self.now, self.sleep = now_fn, sleep_fn
        self.events: deque[tuple[float, int]] = deque()
        self.lock = asyncio.Lock()
        self.day = date.today().isoformat()
        self.day_calls = 0

    async def acquire(self, tokens: int = 0) -> str:
        loop = asyncio.get_running_loop()
        if getattr(self, "_lock_loop", None) is not loop:
            self.lock, self._lock_loop = asyncio.Lock(), loop
        async with self.lock:
            today = date.today().isoformat()
            if today != self.day:
                self.day, self.day_calls = today, 0
            if self.rpd and self.day_calls >= self.rpd:
                return "daily quota reached"
            while True:
                now = self.now()
                while self.events and now - self.events[0][0] >= 60:
                    self.events.popleft()
                waits: list[float] = []
                if self.rpm and len(self.events) >= self.rpm:
                    waits.append(60 - (now - self.events[0][0]))
                if self.tpm:
                    spent = 0
                    for when, used in self.events:
                        spent += used
                        if spent + tokens > self.tpm:
                            waits.append(60 - (now - when))
                            break
                if not waits:
                    break
                await self.sleep(max(0.01, max(waits)))
            self.events.append((self.now(), tokens))
            self.day_calls += 1
            return ""


@dataclass
class Telemetry:
    provider: str
    model: str
    role: str
    tokens_in: int
    tokens_in_estimate: int
    tokens_out: int
    tokens_cached: int
    latency_s: float
    cost: str
    cache_hit: bool
    retries: int
    status_429: int
    reason: str = ""


class LLM:
    def __init__(self, config: Config, client_factory=None, sleep_fn=None):
        self.cfg = config
        self.telemetry: list[Telemetry] = []
        self.context_usage: list[dict] = []
        self.citation_rejects = 0
        self.raw_failures: list[dict] = []
        self._clients: dict[str, Any] = {}
        self._client_factory = client_factory or self._default_client
        self._sleep = sleep_fn or asyncio.sleep
        self._limiter = RateLimiter(config.rpm_limit, config.tpm_limit, config.rpd_limit,
                                    sleep_fn=self._sleep)
        self._sem = asyncio.Semaphore(config.max_concurrency)
        self._cache_dir = Path(config.cache_dir)

    def _default_client(self) -> Any:
        if self.cfg.provider not in self._clients:
            cls = GeminiClient if self.cfg.provider == "gemini" else OpenAIClient
            self._clients[self.cfg.provider] = cls(self.cfg.api_key, self.cfg.llm_timeout_s)
        return self._clients[self.cfg.provider]

    def _cache_key(self, model: str, system: str, user: str, schema: dict) -> str:
        raw = json.dumps([self.cfg.provider, model, system, user, schema],
                         sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _read_cache(self, key: str) -> dict | None:
        path = self._cache_dir / f"{key}.json"
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data.get("text"), str) else None
        except (OSError, ValueError, AttributeError):
            return None

    def _write_cache(self, key: str, text: str, usage: Any) -> None:
        try:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            (self._cache_dir / f"{key}.json").write_text(
                json.dumps({"text": text, "usage": _usage(usage, self.cfg.provider)},
                           ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass  # cache is an optimisation, never a failure

    @staticmethod
    def _validate(text: str | None, model: type[BaseModel]) -> tuple[BaseModel | None, str]:
        if not text:
            return None, "empty response"
        clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip()).strip()
        try:
            raw = json.JSONDecoder().raw_decode(clean[clean.find("{") if "{" in clean else 0:])[0]
            raw = coerce_to_schema(raw, simplified_schema(model))
            return model.model_validate(raw), ""
        except Exception as exc:
            return None, f"invalid JSON: {type(exc).__name__}: {exc}"[:300]

    def _record(self, model: str, role: str, estimate: int, usage: dict | None,
                started: float, cost: str, cache_hit: bool, retries: int,
                n429: int, reason: str) -> None:
        usage = usage or {}
        self.telemetry.append(Telemetry(
            provider=self.cfg.provider, model=model, role=role,
            tokens_in=usage.get("tokens_in", 0), tokens_in_estimate=estimate,
            tokens_out=usage.get("tokens_out", 0), tokens_cached=usage.get("tokens_cached", 0),
            latency_s=round(time.perf_counter() - started, 3), cost=cost,
            cache_hit=cache_hit, retries=retries, status_429=n429, reason=reason))

    async def call_json(self, role: str, system: str, user: str,
                        schema_model: type[BaseModel]) -> tuple[BaseModel | None, str]:
        """Return (validated model | None, reason). Never raises on provider errors."""
        started = time.perf_counter()
        if role not in {"fast", "strong"}:
            reason = f"unknown role: {role}"
            self._record("unknown", role, 0, None, started, "unknown", False, 0, 0, reason)
            return None, reason
        model = self.cfg.model_fast if role == "fast" else self.cfg.model_strong
        if not model:
            reason = f"missing model for role {role}"
            self._record("unknown", role, 0, None, started, "unknown", False, 0, 0, reason)
            return None, reason
        schema = simplified_schema(schema_model, strict=self.cfg.provider == "openai")
        estimate = estimate_tokens(system + user + json.dumps(schema, sort_keys=True))
        key = self._cache_key(model, system, user, schema)
        loop = asyncio.get_running_loop()
        if getattr(self, "_sem_loop", None) is not loop:
            self._sem, self._sem_loop = asyncio.Semaphore(self.cfg.max_concurrency), loop
        async with self._sem:
            cached = self._read_cache(key)
            if cached is not None:
                obj, reason = self._validate(cached["text"], schema_model)
                usage = cached.get("usage") or {}
                self._record(model, role, estimate, usage, started,
                             _price(model, usage), True, 0, 0,
                             "" if obj is not None else reason)
                return (obj, "") if obj is not None else (None, reason)
            try:
                client = self._client_factory()
            except Exception as exc:
                reason = f"LLM client unavailable: {type(exc).__name__}: {exc}"
                self._record(model, role, estimate, None, started, _zero_cost(model), False, 0, 0, reason)
                return None, reason

            retries = n429 = 0
            last = "LLM call failed"
            for parse_attempt in range(MAX_PARSE_ATTEMPTS):
                prompt = user
                if parse_attempt:
                    prompt = (f"{user}\n\nThe previous response was invalid against the "
                              f"schema. Return corrected JSON only. Error: {last}")
                for attempt in range(MAX_TRANSPORT_ATTEMPTS):
                    blocked = await self._limiter.acquire(estimate)
                    if blocked:
                        self._record(model, role, estimate, None, started,
                                     _zero_cost(model), False, retries, n429, blocked)
                        return None, blocked
                    try:
                        text, response = await client.complete(
                            model=model, system=system, user=prompt,
                            schema=schema, timeout_s=self.cfg.llm_timeout_s)
                    except Exception as exc:
                        status = _status(exc)
                        n429 += status == 429
                        if status == 429 and re.search(r"PerDay|per day", str(exc), re.I):
                            last = f"daily quota reached (provider): {exc}"[:400]
                            self._record(model, role, estimate, None, started,
                                         _zero_cost(model), False, retries, n429, last)
                            return None, last
                        if status in {429, "timeout"} or (isinstance(status, int) and 500 <= status < 600):
                            if attempt + 1 < MAX_TRANSPORT_ATTEMPTS:
                                retries += 1
                                delay = _retry_after(exc)
                                if delay is None:
                                    delay = min(8.0, 0.5 * 2 ** attempt) + random.uniform(0, 0.3)
                                await self._sleep(delay)
                                continue
                        last = f"{type(exc).__name__}: {exc}"[:300]
                        self._record(model, role, estimate, None, started,
                                     _zero_cost(model), False, retries, n429, last)
                        return None, last
                    obj, reason = self._validate(text, schema_model)
                    if obj is not None:
                        usage = _usage(response, self.cfg.provider)
                        self._write_cache(key, text or "", response)
                        self._record(model, role, estimate, usage, started,
                                     _price(model, usage), False, retries, n429, "")
                        return obj, ""
                    last = reason
                    self.raw_failures.append({"role": role, "model": model,
                                              "attempt": parse_attempt, "reason": reason,
                                              "raw": (text or "")[:4000]})
                    break  # valid JSON transport, bad shape -> one repair attempt
            self._record(model, role, estimate, None, started,
                         _zero_cost(model), False, retries, n429, last)
            return None, last

    async def ocr_page(self, png_bytes: bytes, page_number: int) -> tuple[str | None, str]:
        """Transcribe one rendered page with the active provider's vision model."""
        started = time.perf_counter()
        model = self.cfg.model_fast
        if not model:
            reason = "missing model for role fast"
            self._record("unknown", "ocr", 0, None, started, "unknown", False, 0, 0, reason)
            return None, reason
        estimate = max(1, len(png_bytes) // 1024)
        digest = hashlib.sha256(png_bytes).hexdigest()
        key = hashlib.sha256(json.dumps(
            [self.cfg.provider, model, "ocr", OCR_PROMPT, digest], sort_keys=True).encode()).hexdigest()
        loop = asyncio.get_running_loop()
        if getattr(self, "_sem_loop", None) is not loop:
            self._sem, self._sem_loop = asyncio.Semaphore(self.cfg.max_concurrency), loop
        async with self._sem:
            cached = self._read_cache(key)
            if cached is not None:
                text = cached.get("text") or ""
                usage = cached.get("usage") or {}
                self._record(model, "ocr", estimate, usage, started,
                             _price(model, usage), True, 0, 0, "" if text else "empty cached OCR")
                return text, "" if text else "empty cached OCR"
            blocked = await self._limiter.acquire(estimate)
            if blocked:
                self._record(model, "ocr", estimate, None, started,
                             _zero_cost(model), False, 0, 0, blocked)
                return None, blocked
            try:
                client = self._client_factory()
                text, response = await client.ocr(
                    model=model, png_bytes=png_bytes, prompt=OCR_PROMPT,
                    timeout_s=self.cfg.llm_timeout_s)
            except Exception as exc:
                reason = f"{type(exc).__name__}: {exc}"[:300]
                self._record(model, "ocr", estimate, None, started,
                             _zero_cost(model), False, 0, 0, reason)
                return None, reason
            if not text:
                reason = "empty OCR response"
                self._record(model, "ocr", estimate, None, started,
                             _zero_cost(model), False, 0, 0, reason)
                return None, reason
            self._write_cache(key, text, response)
            usage = _usage(response, self.cfg.provider)
            self._record(model, "ocr", estimate, usage, started,
                         _price(model, usage), False, 0, 0, "")
            return text, ""


def write_run_stats(llm: LLM, out_dir: str | Path, degraded_reason: str = "",
                    extras: dict | None = None) -> Path:
    """Aggregate telemetry for one paper; always written, even when no call happened."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    calls = [asdict(item) for item in llm.telemetry]
    report = {
        "provider": llm.cfg.provider,
        "degraded_reason": degraded_reason,
        "calls": len(calls),
        "cache_hits": sum(call["cache_hit"] for call in calls),
        "retries": sum(call["retries"] for call in calls),
        "status_429": sum(call["status_429"] for call in calls),
        "citations_rejected": llm.citation_rejects,
        "tokens_in_estimate": sum(call["tokens_in_estimate"] for call in calls),
        "tokens_in": sum(call["tokens_in"] for call in calls),
        "tokens_out": sum(call["tokens_out"] for call in calls),
        "tokens_cached": sum(call["tokens_cached"] for call in calls),
        "cost": [call["cost"] for call in calls],
        "context_token_budget": llm.cfg.context_token_budget,
        "context_truncated": sum(1 for item in llm.context_usage
                                 if item.get("truncated") or item.get("truncated_chunks", 0)),
        "context_usage": llm.context_usage,
        "raw_failures": llm.raw_failures,
        "calls_detail": calls,
    }
    report.update(extras or {})
    path = target / "run_stats.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return path