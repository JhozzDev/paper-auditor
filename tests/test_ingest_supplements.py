"""Universal supplementary ingestion: adapters, profiles, honest failures."""
from __future__ import annotations

import sys

import pandas as pd
import pytest

from paper_auditor.ingest.supplements import ingest_supplements


def _ingest(folder, files):
    (folder / "data").mkdir(parents=True, exist_ok=True)
    chunks, profiles = ingest_supplements("demo", folder, files=files)
    ids = [chunk.id for chunk in chunks]
    assert len(ids) == len(set(ids))
    return chunks, profiles


def test_csv_profile_records_columns_dtypes_and_missing(tmp_path):
    folder = tmp_path / "paper"
    (folder / "data").mkdir(parents=True)
    (folder / "data" / "cohort.csv").write_text(
        "age,score\n30,1.5\n,2.5\n25,\n", encoding="utf-8")
    files = [{"path": "data/cohort.csv", "size": 24, "category": "data"}]
    chunks, profiles = _ingest(folder, files)
    sheet = profiles[0]["sheets"][0]
    assert profiles[0]["status"] == "ingested"
    assert profiles[0]["rows"] == 3
    assert sheet["column_names"] == ["age", "score"]
    assert set(sheet["dtypes"]) == {"age", "score"}
    assert sheet["missing"] == 2
    assert sheet["missing_by_column"] == {"age": 1, "score": 1}
    assert any(":profile:cohort" in chunk.id for chunk in chunks)


def test_json_records_become_a_table(tmp_path):
    folder = tmp_path / "paper"
    (folder / "data").mkdir(parents=True)
    (folder / "data" / "rows.json").write_text(
        '[{"a": 1, "b": "x"}, {"a": 2}]', encoding="utf-8")
    files = [{"path": "data/rows.json", "size": 26, "category": "data"}]
    chunks, profiles = _ingest(folder, files)
    assert profiles[0]["status"] == "ingested"
    assert profiles[0]["structure"] == "records"
    assert profiles[0]["rows"] == 2
    sheet = profiles[0]["sheets"][0]
    assert sheet["column_names"] == ["a", "b"]
    assert sheet["missing"] == 1


def test_json_object_records_keys(tmp_path):
    folder = tmp_path / "paper"
    (folder / "data").mkdir(parents=True)
    (folder / "data" / "meta.json").write_text(
        '{"study": "demo", "n": 12}', encoding="utf-8")
    files = [{"path": "data/meta.json", "size": 25, "category": "data"}]
    chunks, profiles = _ingest(folder, files)
    assert profiles[0]["status"] == "ingested"
    assert profiles[0]["structure"] == "object"
    assert set(profiles[0]["keys"]) == {"n", "study"}
    assert chunks and "study" in chunks[0].text


def test_invalid_json_is_unreadable_with_error(tmp_path):
    folder = tmp_path / "paper"
    (folder / "data").mkdir(parents=True)
    (folder / "data" / "bad.json").write_text("{not json", encoding="utf-8")
    files = [{"path": "data/bad.json", "size": 9, "category": "data"}]
    _, profiles = _ingest(folder, files)
    assert profiles[0]["status"] == "unreadable"
    assert "JSONDecodeError" in profiles[0]["error"]


def test_parquet_roundtrip_when_engine_available(tmp_path):
    pytest.importorskip("pyarrow")
    folder = tmp_path / "paper"
    (folder / "data").mkdir(parents=True)
    frame = pd.DataFrame({"x": [1, 2], "y": [1.5, None]})
    path = folder / "data" / "values.parquet"
    frame.to_parquet(path)
    files = [{"path": "data/values.parquet", "size": path.stat().st_size,
              "category": "data"}]
    chunks, profiles = _ingest(folder, files)
    assert profiles[0]["status"] == "ingested"
    assert profiles[0]["kind"] == "parquet"
    assert profiles[0]["rows"] == 2
    assert profiles[0]["sheets"][0]["missing"] == 1


def test_rdata_without_pyreadr_is_explicitly_unparsed(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "pyreadr", None)
    folder = tmp_path / "paper"
    (folder / "data").mkdir(parents=True)
    (folder / "data" / "analysis.rda").write_bytes(b"not an R data file")
    files = [{"path": "data/analysis.rda", "size": 18, "category": "data"}]
    _, profiles = _ingest(folder, files)
    assert profiles[0]["status"] == "unreadable"
    assert "pyreadr" in profiles[0]["reason"]
