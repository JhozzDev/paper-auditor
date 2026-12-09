"""BM25 evidence retrieval for one claim, bounded by the local token budget."""
from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from .llm import estimate_tokens
from .schema import Chunk, Claim

TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
FIGURE_RE = re.compile(r"(?:extended\s+data\s*)?(?:fig(?:ure)?\.?|table)\s*\d+[a-z]?",
                       re.IGNORECASE)


def _tokens(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_RE.findall(text)]


def _numbers(text: str) -> set[str]:
    return {number.rstrip(".") for number in NUMBER_RE.findall(text)}


def _refs(text: str) -> set[str]:
    return {re.sub(r"[^a-z0-9]", "", match.group(0).lower())
            for match in FIGURE_RE.finditer(text)}


def _tabular_text(chunk: Chunk) -> str:
    """Profiles describe columns and row counts; never paste thousands of rows."""
    if chunk.kind == "sheet" or chunk.meta.get("profile_only"):
        return chunk.text.split("\n")[0][:400]
    return chunk.text


_CORPUS_CACHE: dict = {}


def _bm25(chunks: list[Chunk], corpus: list[str]):
    """Single-entry cache: judge() retrieves once per claim over the same corpus."""
    import hashlib

    digest = hashlib.sha1()
    for chunk, text in zip(chunks, corpus):
        digest.update(chunk.id.encode("utf-8"))
        digest.update(str(len(text)).encode("ascii"))
        digest.update(text[:60].encode("utf-8", "ignore"))
    key = digest.hexdigest()
    cached = _CORPUS_CACHE.get("entry")
    if cached is not None and cached[0] == key:
        return cached[1]
    model = BM25Okapi([_tokens(text) for text in corpus]) if chunks else None
    _CORPUS_CACHE["entry"] = (key, model)
    return model


def _fits(text: str, room: int) -> tuple[str, bool]:
    limit = max(0, 4 * room - 3)
    if len(text) <= limit:
        return text, False
    return text[:limit], True


def retrieve(claim: Claim, chunks: list[Chunk], budget: int,
             top_k: int = 8) -> tuple[str, dict]:
    """Return a bounded context plus a record of what was truncated or omitted."""
    budget = max(100, budget)
    statement_tokens = estimate_tokens(claim.statement)
    available = max(1, budget - statement_tokens - 64)
    corpus = [_tabular_text(chunk) for chunk in chunks]
    query = _tokens(claim.statement)
    scores = [0.0] * len(chunks)
    if chunks and any(corpus):
        model = _bm25(chunks, corpus)
        if model is not None:
            scores = [float(score) for score in model.get_scores(query)]
    claim_numbers = _numbers(claim.statement)
    for value in claim.reported_values:
        claim_numbers |= _numbers(value)
    claim_refs = _refs(claim.statement)
    for index, chunk in enumerate(chunks):
        text = _tabular_text(chunk)
        scores[index] += 3.0 * len(claim_numbers & _numbers(text))
        keys = f"{chunk.id} {chunk.label or ''}".lower()
        scores[index] += 4.0 * sum(1 for ref in claim_refs if ref in re.sub(r"[^a-z0-9]", "", keys))

    ranked = sorted(range(len(chunks)), key=lambda index: (-scores[index], index))
    mandatory = [index for index, chunk in enumerate(chunks)
                 if chunk.id in claim.source_chunk_ids
                 or any(ref in re.sub(r"[^a-z0-9]", "", f"{chunk.id} {chunk.label or ''}".lower())
                        for ref in claim_refs)]
    selected = mandatory + [index for index in ranked if index not in mandatory][:top_k]
    parts: list[str] = []
    used = 0
    truncated: list[str] = []
    omitted: list[str] = []
    for index in selected:
        chunk = chunks[index]
        room = available - used
        if room < 8:
            omitted.append(chunk.id)
            continue
        text, cut = _fits(_tabular_text(chunk), room)
        truncated += [chunk.id] if cut else []
        used += estimate_tokens(text)
        parts.append(f"[{chunk.id}] (section: {chunk.section or 'unknown'}, "
                     f"kind: {chunk.kind})\n{text}")
    record = {"claim_id": claim.id, "budget": budget,
              "tokens": used + statement_tokens, "retrieved": [chunks[i].id for i in selected],
              "included": [chunks[i].id for i in selected if chunks[i].id not in omitted],
              "truncated": truncated, "omitted": omitted}
    return "\n\n".join(parts), record
