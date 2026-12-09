"""Environment-only configuration for ingestion and the optional LLM judge."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROVIDERS = ("gemini", "openai")
KEY_VARS = {"gemini": "GEMINI_API_KEY", "openai": "OPENAI_API_KEY"}


def _int_env(name: str, default: int | None) -> int | None:
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _float_env(name: str, default: float) -> float:
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _bool_env(name: str, default: bool) -> bool:
    raw = (os.environ.get(name) or "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


@dataclass
class Config:
    """Tunables for ingestion and the judge. Secrets and models come from the env."""

    lang: str = "en"
    out_dir: Path = Path("outputs")
    max_claims: int = 8
    max_pages: int | None = None
    provider: str = "gemini"
    api_key: str = field(default="", repr=False)  # never logged or serialised
    model_fast: str = ""
    model_strong: str = ""
    max_concurrency: int = 2
    llm_timeout_s: float = 90.0
    context_token_budget: int = 6000
    numeric_timeout_s: float = 20.0
    ocr_enabled: bool = True
    ocr_max_pages: int = 12
    ocr_dpi: int = 110
    allow_code_execution: bool = False  # opt-in: untrusted code never runs by default
    code_exec_timeout_s: float = 120.0
    cache_dir: Path = Path(".cache/llm")
    rpm_limit: int | None = None
    tpm_limit: int | None = None
    rpd_limit: int | None = None
    no_llm: bool = False
    claims_only: bool = False  # extract claims with the LLM, skip the verdict judge

    @classmethod
    def load(cls, lang: str = "en", out_dir: str | Path = "outputs") -> "Config":
        provider = (os.environ.get("PROVIDER") or "gemini").strip().lower()
        if provider not in PROVIDERS:
            provider = "gemini"
        return cls(
            lang=lang if lang in {"en", "es"} else "en",
            out_dir=Path(out_dir),
            max_claims=_int_env("MAX_CLAIMS", 8) or 8,
            max_pages=_int_env("MAX_PAGES", None),
            provider=provider,
            api_key=(os.environ.get(KEY_VARS[provider]) or "").strip(),
            model_fast=(os.environ.get("MODEL_FAST") or "").strip(),
            model_strong=(os.environ.get("MODEL_STRONG") or "").strip(),
            max_concurrency=max(1, _int_env("MAX_CONCURRENCY", 2) or 2),
            llm_timeout_s=_float_env("LLM_TIMEOUT_S", 90.0),
            context_token_budget=max(100, _int_env("CONTEXT_TOKEN_BUDGET", 6000) or 6000),
            numeric_timeout_s=_float_env("NUMERIC_TIMEOUT_S", 20.0),
            ocr_enabled=_bool_env("OCR_ENABLED", True),
            ocr_max_pages=max(1, _int_env("OCR_MAX_PAGES", 12) or 12),
            ocr_dpi=max(72, _int_env("OCR_DPI", 110) or 110),
            allow_code_execution=_bool_env("ALLOW_CODE_EXECUTION", False),
            code_exec_timeout_s=_float_env("CODE_EXEC_TIMEOUT_S", 120.0),
            cache_dir=Path(os.environ.get("CACHE_DIR") or ".cache/llm"),
            rpm_limit=_int_env("RPM_LIMIT", None),
            tpm_limit=_int_env("TPM_LIMIT", None),
            rpd_limit=_int_env("RPD_LIMIT", None),
        )

    def llm_issues(self) -> list[str]:
        """Why the judge cannot run; an empty list means it is ready."""
        if self.no_llm:
            return ["LLM disabled by --no-llm"]
        issues: list[str] = []
        if self.provider not in PROVIDERS:
            issues.append(f"unsupported PROVIDER: {self.provider}")
        elif not self.api_key:
            issues.append(f"missing {KEY_VARS[self.provider]}")
        if not self.model_fast:
            issues.append("missing MODEL_FAST")
        if not self.model_strong:
            issues.append("missing MODEL_STRONG")
        return issues
