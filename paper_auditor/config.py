"""Phase-1 configuration. No API keys and no network access are used."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Config:
    """Tunables for deterministic ingestion and reporting."""

    lang: str = "en"
    out_dir: Path = Path("outputs")
    max_claims: int = 8
    min_claims: int = 3
    max_pages: int | None = None
    ocr_enabled: bool = False

    @classmethod
    def load(cls, lang: str = "en", out_dir: str | Path = "outputs") -> "Config":
        return cls(
            lang=lang if lang in {"en", "es"} else "en",
            out_dir=Path(out_dir),
            max_claims=int(os.environ.get("MAX_CLAIMS", "8")),
            min_claims=int(os.environ.get("MIN_CLAIMS", "3")),
            max_pages=int(os.environ["MAX_PAGES"]) if os.environ.get("MAX_PAGES") else None,
            ocr_enabled=os.environ.get("OCR_ENABLED", "0").strip().lower()
            in {"1", "true", "yes", "on"},
        )
