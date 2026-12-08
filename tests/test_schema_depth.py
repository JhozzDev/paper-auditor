from paper_auditor.gaps import GapReport
from paper_auditor.judge import JudgementBatch, JudgementItem
from paper_auditor.llm import coerce_to_schema, simplified_schema


def test_judge_schema_keeps_nested_types():
    item = simplified_schema(JudgementBatch)["properties"]["claims"]["items"]
    assert item["properties"]["citations"]["type"] == "array"
    assert item["properties"]["citations"]["items"]["properties"]["chunk_id"]["type"] == "string"
    assert "enum" in item["properties"]["verdict"]


def test_gap_schema_keeps_citations_as_array():
    problem = simplified_schema(GapReport)["properties"]["documented_problems"]["items"]
    assert problem["properties"]["citations"]["type"] == "array"


def test_string_encoded_list_is_coerced():
    raw = {"claims": [{"id": "C1", "verdict": "Supported", "confidence": "low",
                       "rationale": "x", "citations": "[a:p1:c1]", "sub_findings": []}]}
    fixed = coerce_to_schema(raw, simplified_schema(JudgementBatch))
    batch = JudgementBatch.model_validate(fixed)
    assert batch.claims[0].citations[0].chunk_id == "a:p1:c1"


def test_citation_without_quote_does_not_sink_the_item():
    item = JudgementItem.model_validate({"id": "C1", "verdict": "Cannot be assessed",
                                        "confidence": "low", "rationale": "x",
                                        "citations": "a:p1:c1"})
    assert item.citations[0].quote == ""