"""Deterministic sentence splitting shared by chunking and claim extraction.

A naive ``[.!?]`` split cuts "Fig. 1", "et al." and "www.nejm.org" mid-sentence,
which is how a claim ends up as "... (Fig.". One guard, used everywhere.

Superscript references glued to the period ("diabetes.5 Despite", "alone.18,19 We")
are also boundaries; the reference digits stay at the end of the preceding span so
every span remains a literal substring of the input.
"""
from __future__ import annotations

import re

ABBREVIATIONS = {
    "fig", "figs", "figure", "figures", "eq", "eqs", "ref", "refs", "no", "nos",
    "vs", "al", "et", "e.g", "i.e", "eg", "ie", "approx", "ca", "cf", "dr", "mr",
    "mrs", "ms", "st", "suppl", "supp", "tab", "sec", "sect", "vol", "pp", "ed",
    "eds", "resp", "www", "etc",
}
_BOUNDARY = re.compile(r"(?<=[.!?])\s+")
# "diabetes.5 Despite", "alone.18,19 We": a letter or ")" + end punctuation + reference digits.
_SUP_END = re.compile(
    r"(?<=[A-Za-z\)])[.!?]\d{1,3}(?:[,\u2013\-]\d{1,3})*(?=\s+[A-Z(\[\"'])")
_WS = re.compile(r"\s+")


def _is_abbreviation(head: str) -> bool:
    tail = head.rstrip().rstrip("\"')]")
    match = re.search(r"([A-Za-z][A-Za-z.]*)$", tail)
    if not match:
        return False
    token = match.group(1).rstrip(".")
    if token.lower() in ABBREVIATIONS:
        return True
    return len(token) == 1 and token.isalpha()  # initials: "J. B. Meigs"


def _cuts(text: str) -> list[tuple[int, int, int]]:
    """Candidate boundaries as (sentence_end, next_sentence_start, head_end_for_abbrev_check)."""
    cuts = [(m.start(), m.end(), m.start()) for m in _BOUNDARY.finditer(text)]
    for match in _SUP_END.finditer(text):
        ws = _WS.match(text, match.end())
        if ws:
            # head_end stops before the punctuation so "Fig.5 The" is still caught as "Fig".
            cuts.append((match.end(), ws.end(), match.start()))
    cuts.sort()
    return cuts


def sentences_with_spans(text: str) -> list[tuple[int, int]]:
    """Sentence spans over the raw text, so a citation stays a literal substring.

    A fragment that starts with a lowercase letter is glued to the previous span.
    Column and page breaks often resume a sentence that way.
    """
    spans: list[tuple[int, int]] = []
    start = 0
    for cut, nxt, head_end in _cuts(text):
        if cut < start:
            continue
        following = text[nxt:nxt + 1]
        if _is_abbreviation(text[start:head_end]):
            continue
        if not following or not (following.isupper() or following.isdigit()
                                 or following in "\"'(["):
            continue  # lowercase continuation, not a sentence boundary
        spans.append((start, cut))
        start = nxt
    spans.append((start, len(text)))
    merged: list[tuple[int, int]] = []
    for span_start, span_end in spans:
        if not text[span_start:span_end].strip():
            continue
        piece = text[span_start:span_end].lstrip()
        if merged and piece[:1].islower():
            merged[-1] = (merged[-1][0], span_end)
        else:
            merged.append((span_start, span_end))
    return merged


def split_sentences(text: str) -> list[str]:
    return [text[s:e].strip() for s, e in sentences_with_spans(text)]