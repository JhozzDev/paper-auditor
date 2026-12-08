"""Schema contracts: required fields, label mapping, summary limit, 7 sections."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from paper_auditor.dossier import assemble_dossier, render_markdown
from paper_auditor.schema import (Check, CheckStatus, Chunk, Citation, Claim,
                                  ClaimVerdict, Dossier, Gap, GapKind, Recommendation,
                                  RubricLabel, Verdict, coerce_rubric_label)


def make_chunk() -> Chunk:
    return Chunk(id="p:p1:sabstract:c1", paper_id="p", kind="text",
                 text="The intervention reduced risk by 20% (p = 0.01).",
                 page=1, section="Abstract", label="p. 1 / Abstract",
                 file="paper.pdf")


def test_chunk_requires_stable_identity_fields():
    chunk = make_chunk()
    assert chunk.paper_id == "p"
    assert chunk.file == "paper.pdf"
    assert chunk.page == 1
    assert chunk.line_start is None


def test_claim_verdict_maps_rubric_labels():
    assert ClaimVerdict(verdict=Verdict.supported).rubric_label is RubricLabel.verified
    assert ClaimVerdict(verdict=Verdict.not_supported).rubric_label is RubricLabel.contradicted
    assert ClaimVerdict(verdict=Verdict.cannot).rubric_label is RubricLabel.cannot
    assert coerce_rubric_label(RubricLabel.verified, Verdict.partial) is RubricLabel.cannot
    partial = ClaimVerdict(verdict=Verdict.partial, rubric_label=RubricLabel.contradicted)
    assert partial.rubric_label is RubricLabel.contradicted


def test_claim_exposes_a_claim_verdict():
    claim = Claim(id="C1", statement="Risk fell.", verdict=Verdict.cannot,
                  rubric_label=RubricLabel.cannot, notes="no evidence")
    assert claim.claim_verdict().verdict is Verdict.cannot
    assert claim.claim_verdict().notes == "no evidence"


def test_summary_over_150_words_is_rejected():
    long_summary = " ".join(["word"] * 151)
    with pytest.raises(ValidationError):
        Dossier(paper_id="p", title="T", summary=long_summary)


def test_gap_kinds_are_explicit():
    assert GapKind.documented.value == "documented_problem"
    assert GapKind.missing.value == "missing_information"
    gap = Gap(kind=GapKind.missing, text="No raw data was supplied.")
    assert gap.citations == []


def test_dossier_renders_the_seven_required_sections():
    chunk = make_chunk()
    claim = Claim(id="C1", statement="The intervention reduced risk by 20%.",
                  source_chunk_ids=[chunk.id], verdict=Verdict.cannot,
                  rubric_label=RubricLabel.cannot, notes="Phase 1 placeholder.",
                  citations=[Citation(chunk_id=chunk.id,
                                      quote="reduced risk by 20% (p = 0.01)",
                                      location="p. 1, section Abstract")])
    check = Check(name="pdf_text", status=CheckStatus.passed, detail="1 page read.",
                  citations=claim.citations)
    gap = Gap(kind=GapKind.missing, text="No analysis code was supplied.")
    dossier = assemble_dossier("p", "Synthetic", [claim], [check], [gap],
                               ["Could the authors provide code?"])
    markdown = render_markdown(dossier)
    for heading in ["## Summary", "## Main claims", "## Evidence check",
                    "## Data and code check", "## Reporting gaps",
                    "### Documented problems", "### Missing information",
                    "## Questions for the authors", "## Recommendation"]:
        assert heading in markdown
    assert len(dossier.summary.split()) <= 150
    assert dossier.recommendation is Recommendation.not_determined
    assert dossier.confidence == "low"
