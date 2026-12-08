"""Keep the test suite offline and deterministic: no LLM key, no LLM request."""
from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _no_llm_credentials(monkeypatch):
    for name in ("PROVIDER", "GEMINI_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
