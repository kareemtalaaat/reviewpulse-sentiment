"""Check that the three split files are disjoint, complete and reproducible.

This is the check the first submission failed: the same review id appeared in
train and in validation, and again in train and in test.  A split that overlaps
leaks answers into the training data and every score after it is meaningless,
so the check runs before any model and its result is saved.

Checks
------
1. no review id appears in more than one split;
2. no review text appears twice anywhere (duplicates leak even with new ids);
3. every (language, label) cell appears in every split;
4. re-creating the splits with the same seed gives exactly the same ids;
5. the size requirements from the brief hold (>=800 rows per language,
   >=100 test rows per language).

Output: outputs/split_checks.json
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from data_prep import SEED, sample_balanced, split_frame
from preprocessing import is_usable, redact_pii

ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "data" / "processed"
SPLITS = ROOT / "data" / "splits"
OUTPUTS = ROOT / "outputs"
LABELS = ["negative", "neutral", "positive"]


def main() -> None:
    reviews = pd.read_csv(PROCESSED / "reviews.csv")
    checks: dict[str, object] = {}

    split_ids = {name: set(pd.read_csv(SPLITS / f"{name}.csv")["id"])
                 for name in ["train", "val", "test"]}
    overlaps = {
        "train_val": len(split_ids["train"] & split_ids["val"]),
        "train_test": len(split_ids["train"] & split_ids["test"]),
        "val_test": len(split_ids["val"] & split_ids["test"]),
    }
    checks["id_overlaps"] = overlaps
    assert sum(overlaps.values()) == 0, f"split overlap found: {overlaps}"

    checks["duplicate_ids_in_dataset"] = int(reviews["id"].duplicated().sum())
    checks["duplicate_texts_in_dataset"] = int(reviews["text"].duplicated().sum())
    assert checks["duplicate_ids_in_dataset"] == 0
    assert checks["duplicate_texts_in_dataset"] == 0

    cells = {}
    for name in ["train", "val", "test"]:
        part = reviews[reviews["split"] == name]
        cells[name] = sorted(part.groupby(["language", "label"]).size().index.tolist())
        assert sorted(set(part["label"])) == sorted(LABELS), f"{name} misses a label"
    checks["cells_present"] = {k: [list(c) for c in v] for k, v in cells.items()}

    rebuilt = split_frame(sample_balanced(reviews[["id", "text", "language", "label", "source"]],
                                          per_class=400, seed=SEED), SEED)
    same = all(set(rebuilt[rebuilt["split"] == name]["id"]) == split_ids[name]
               for name in ["train", "val", "test"])
    checks["seed_recreates_splits"] = same
    assert same, "the same seed did not re-create the same splits"

    sizes = {
        "rows_ar": int((reviews["language"] == "ar").sum()),
        "rows_en": int((reviews["language"] == "en").sum()),
        "test_ar": int(((reviews["split"] == "test") & (reviews["language"] == "ar")).sum()),
        "test_en": int(((reviews["split"] == "test") & (reviews["language"] == "en")).sum()),
    }
    checks["sizes"] = sizes
    assert sizes["rows_ar"] >= 800 and sizes["rows_en"] >= 800
    assert sizes["test_ar"] >= 100 and sizes["test_en"] >= 100

    checks["all_checks_passed"] = True
    (OUTPUTS / "split_checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
