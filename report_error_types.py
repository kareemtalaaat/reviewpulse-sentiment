"""Count the hand-written error types and pull two examples of each top type.

Run after error_analysis.csv has been tagged by hand.  The counts and the
examples here are the ones quoted in REPORT.md, so every number in the report
comes from a file in the repository.

Output: outputs/error_type_counts.csv
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"


def main() -> None:
    errors = pd.read_csv(ROOT / "error_analysis.csv", encoding="utf-8-sig")
    assert errors["error_type"].notna().all(), "some errors are not tagged"
    counts = (errors.groupby(["error_type", "language"]).size().unstack(fill_value=0)
              .assign(total=lambda d: d.sum(axis=1))
              .sort_values("total", ascending=False))
    counts.to_csv(OUTPUTS / "error_type_counts.csv", encoding="utf-8")
    print(counts.to_string())
    print()
    for error_type in counts.index[:3]:
        examples = errors[errors["error_type"] == error_type].head(2)
        print(f"== {error_type} ({counts.loc[error_type, 'total']} rows)")
        for row in examples.itertuples():
            print(f"   {row.review_id} [{row.language}] {row.true_label} -> {row.predicted_label}: "
                  f"{str(row.text)[:120]}")


if __name__ == "__main__":
    main()
