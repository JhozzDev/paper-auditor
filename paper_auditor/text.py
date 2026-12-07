"""Deterministic sentence splitting shared by chunking and claim extraction.

A naive ``[.!?]`` split cuts "Fig. 1", "et al." and "www.nejm.org" mid-sentence,
which is how a claim ends up as "... (Fig.". One guard, used everywhere.
"""
from __future__ import annotations

import re

ABBREVIATIONS = {
    "fig", "figs", "figure", "eq", "eqs", "ref", "refs", "no", "vs", "al",
    "e.g", "i.e", "approx", "ca", "cf", "dr", "mr", "mrs", "ms", "st", "suppl",
    "supp", "tab", "sec", "sect", "vol", "pp", "ed", "eds", "resp", "www", "etc",
}
_BOUNDARY = re.compile(r"(?<=[.!?])\s+")


def _is_abbreviation(head: str) -> bool:
    tail = head.rstrip().rstrip("\"')]")
    match = re.search(r"([A-Za-z][A-Za-z.]*)$", tail)
    if not match:
        return False
    token = match.group(1).rstrip(".")
    if token.lower() in ABBREVIATIONS:
        return True
    return len(token) == 1 and token.isalpha()  # initials: "J. B. Meigs"


def sentences_with_spans(text: str) -> list[tuple[int, int]]:
    """Sentence spans over the raw text, so a citation stays a literal substring."""
    spans: list[tuple[int, int]] = []
    start = 0
    for match in _BOUNDARY.finditer(text):
        following = text[match.end():match.end() + 1]
        if _is_abbreviation(text[start:match.start()]):
            continue
        if not following or not (following.isupper() or following.isdigit()
                                 or following in "\"'(["):
            continue  # lowercase continuation, not a sentence boundary
        spans.append((start, match.start()))
        start = match.end()
    spans.append((start, len(text)))
    return [(s, e) for s, e in spans if text[s:e].strip()]


def split_sentences(text: str) -> list[str]:
    return [text[s:e].strip() for s, e in sentences_with_spans(text)]
