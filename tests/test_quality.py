"""Regression tests for the four quality areas: sentences, claims, chunks, sections."""
from __future__ import annotations

import pandas as pd

from paper_auditor.claims import extract_placeholder_claims
from paper_auditor.ingest.supplements import ingest_supplements
from paper_auditor.schema import Chunk, EvaluationStatus
from paper_auditor.text import split_sentences
from review import _dedupe, run_review


def make_chunk(text: str, chunk_id: str = "p:p1:sresults:c1", section: str = "Results"):
    return Chunk(id=chunk_id, paper_id="p", kind="text", text=text, page=1,
                 section=section, label=f"p. 1 / {section}", file="paper.pdf")


def test_splitter_keeps_abbreviations_and_initials_inside_sentences():
    text = ("As shown in Fig. 1 by J. B. Meigs et al., the score predicted diabetes. "
            "The effect was large (p = 0.003).")
    assert split_sentences(text) == [
        "As shown in Fig. 1 by J. B. Meigs et al., the score predicted diabetes.",
        "The effect was large (p = 0.003)."]


def test_claims_are_complete_literal_sentences_with_a_section():
    full = ("The genotype score predicted incident diabetes in the cohort "
            "(hazard ratio 1.12; n = 1,200).")
    fragment = "without the genotype score and the model improved markedly."
    chunks = [make_chunk(full), make_chunk(fragment, "p:p1:sresults:c2")]
    claims = extract_placeholder_claims(chunks, limit=8, stats={})
    assert len(claims) == 1
    claim = claims[0]
    assert claim.statement == full
    assert claim.section == "Results"
    assert claim.citations[0].quote in full
    assert claim.evaluation is EvaluationStatus.not_evaluated


def test_near_duplicate_claims_are_reported_not_repeated():
    sentence = ("The genotype score predicted incident diabetes in the cohort "
                "(hazard ratio 1.12; n = 1,200).")
    chunks = [make_chunk(sentence, "p:p1:sresults:c1"),
              make_chunk(sentence, "p:p2:sresults:c1")]
    stats: dict = {}
    claims = extract_placeholder_claims(chunks, limit=8, stats=stats)
    assert len(claims) == 1
    assert stats["duplicates_removed"] == 1


def test_colliding_chunk_ids_are_renamed_and_both_chunks_survive():
    errors: list[str] = []
    chunks, collisions = _dedupe([make_chunk("First."), make_chunk("Second.")], errors)
    assert collisions == 1
    assert [chunk.text for chunk in chunks] == ["First.", "Second."]
    assert chunks[1].id.endswith("~2")
    assert any("renamed" in error for error in errors)


def test_each_sheet_keeps_its_own_chunk_id(tmp_path):
    folder = tmp_path / "paper"
    folder.mkdir()
    workbook = folder / "data" / "tables.xlsx"
    workbook.parent.mkdir()
    with pd.ExcelWriter(workbook) as writer:
        pd.DataFrame({"a": [1, 2]}).to_excel(writer, sheet_name="Table S1", index=False)
        pd.DataFrame({"b": [3, 4]}).to_excel(writer, sheet_name="Table S2", index=False)
    files = [{"path": "data/tables.xlsx", "size": workbook.stat().st_size,
              "category": "data"}]
    chunks, profiles = ingest_supplements("p", folder, files=files)
    ids = [chunk.id for chunk in chunks]
    assert len(ids) == len(set(ids))
    assert {profile["status"] for profile in profiles} == {"ingested"}
    assert [sheet["name"] for sheet in profiles[0]["sheets"]] == ["Table S1", "Table S2"]
    assert any(":profile:Table_S1" in chunk_id for chunk_id in ids)
    assert any(":profile:Table_S2" in chunk_id for chunk_id in ids)


def test_unparsed_file_is_a_limitation_not_an_author_question(tmp_path):
    folder = tmp_path / "paper"
    folder.mkdir()
    (folder / "README.md").write_text(
        "# A study\n\nA treatment reduced the endpoint.\n", encoding="utf-8")
    (folder / "data").mkdir()
    (folder / "data" / "analysis.rda").write_bytes(b"not an R data file")
    dossier, _ = run_review(folder, out_dir=tmp_path / "outputs")
    assert dossier.questions == [
        "Could you provide the analysis code and software versions needed to "
        "reproduce the reported results?"]
    assert any("Unparsed file" in item and "analysis.rda" in item
               for item in dossier.limitations)
