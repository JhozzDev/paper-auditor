"""A fabricated citation must never survive verification."""
from __future__ import annotations

from paper_auditor.schema import (Check, CheckStatus, Chunk, Citation, Claim,
                                  RubricLabel, Verdict)
from paper_auditor.verify_citations import (describe_chunk, quote_in_chunk,
                                            verify_citation, verify_citations,
                                            verify_claim)


def make_chunk(**overrides) -> Chunk:
    data = dict(
        id="demo:p1:sresults:c1", paper_id="demo", kind="text",
        text="The genotype score was associated with incident diabetes "
             "(HR 1.12, 95% CI 1.05–1.20, p = 0.003; n = 1,200).",
        page=1, section="Results", label="p. 1 / Results", file="paper.pdf")
    data.update(overrides)
    return Chunk(**data)


def test_exact_and_normalized_quotes_are_accepted():
    chunk = make_chunk()
    assert quote_in_chunk("HR 1.12, 95% CI 1.05–1.20", chunk.text)
    assert quote_in_chunk("hr  1.12, 95% ci 1.05-1.20", chunk.text)
    assert quote_in_chunk("The genotype score was associated", chunk.text)


def test_invented_chunk_id_is_rejected():
    chunk = make_chunk()
    citation = Citation(chunk_id="demo:p9:sfake:c1", quote="HR 1.12")
    verified, reason = verify_citation(citation, {chunk.id: chunk})
    assert verified is None
    assert "unknown chunk_id" in reason


def test_invented_quote_is_rejected():
    chunk = make_chunk()
    citation = Citation(chunk_id=chunk.id, quote="HR 9.99, 95% CI 8.00-10.00")
    verified, reason = verify_citation(citation, {chunk.id: chunk})
    assert verified is None
    assert "quote not found" in reason


def test_invalid_citation_is_dropped_from_the_list():
    chunk = make_chunk()
    citations = [Citation(chunk_id=chunk.id,
                          quote="associated with incident diabetes (HR 1.12"),
                 Citation(chunk_id="invented", quote="HR 1.12")]
    valid, issues = verify_citations(citations, {chunk.id: chunk})
    assert len(valid) == 1
    assert valid[0].chunk_id == chunk.id
    assert any("invented" in issue for issue in issues)


def test_verdict_downgrades_when_no_citation_survives():
    chunk = make_chunk()
    claim = Claim(id="C1", statement="The score predicted diabetes.",
                  verdict=Verdict.supported, rubric_label=RubricLabel.verified,
                  confidence="high",
                  citations=[Citation(chunk_id=chunk.id, quote="fabricated sentence")])
    checked, issues = verify_claim(claim, {chunk.id: chunk})
    assert checked.verdict is Verdict.cannot
    assert checked.rubric_label is RubricLabel.cannot
    assert checked.confidence == "low"
    assert checked.citations == []
    assert issues


def test_locations_are_translated_from_chunk_ids():
    table = make_chunk(id="demo:table2", kind="table", page=3, section="Results",
                       label="Table 2", file="paper.pdf")
    code = make_chunk(id="demo:file:analysis.py:L1-10", kind="code", page=None,
                      section=None, label="analysis.py:L1-10",
                      file="analysis.py", line_start=1, line_end=10)
    assert describe_chunk(table) == "p. 3, Results, Table 2"
    assert describe_chunk(code) == "analysis.py:L1-10"
    verified, _ = verify_citation(
        Citation(chunk_id=table.id, quote="associated with incident diabetes (HR 1.12"),
        {table.id: table})
    assert verified is not None and verified.location == "p. 3, Results, Table 2"


def test_quote_too_short_is_not_evidence():
    chunk = make_chunk()
    verified, reason = verify_citation(Citation(chunk_id=chunk.id, quote="HR 1.12"),
                                       {chunk.id: chunk})
    assert verified is None
    assert "quote not found" in reason
