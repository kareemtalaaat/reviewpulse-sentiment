from pathlib import Path

import pandas as pd


def test_tagged_validation_errors():
    path = Path("reports/error_analysis.csv")
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")
    rows = pd.read_csv(path, encoding="utf-8-sig")
    assert len(rows) >= 40
    assert (rows["language"] == "ar").sum() >= 15
    assert rows["confidence"].is_monotonic_decreasing
    assert rows["validation_id"].is_unique
    assert (rows["true_label"] != rows["predicted_label"]).all()
    assert rows[["error_type", "quote", "note", "proposed_fix"]].notna().all().all()
    assert (rows["split"] == "validation").all()
    assert (rows["tag_source"] == "manual").all()
    assert all(quote in text for quote, text in zip(rows["quote"], rows["text"]))
    validation = Path("data/processed/val.csv")
    if validation.exists():
        source = pd.read_csv(validation).iloc[rows["validation_id"].to_numpy()]
        assert source["text"].tolist() == rows["text"].tolist()
        assert source["label"].tolist() == rows["true_label"].tolist()
        assert source["language"].tolist() == rows["language"].tolist()
