"""Export the misclassified validation reviews for hand tagging.

The rows come from the chosen model's validation predictions, sorted by the
model's confidence from highest to lowest, because a confident wrong answer is
the most informative one.  The text is truncated to 200 characters and any
e-mail address or phone number is masked before it is written, so the file can
be opened and shared for grading without exposing personal data.

`error_type` is filled in by hand afterwards.  The tag set is fixed in advance
(see ERROR_TYPES) so the counts mean something.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from preprocessing import redact_pii

ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
LABELS = ["negative", "neutral", "positive"]

# Fixed before tagging, kept small on purpose.
ERROR_TYPES = {
    "label_noise": "the star rating and the words disagree",
    "sarcasm": "the words say the opposite of the intended meaning",
    "negation": "a negation or exception is missed or attached to the wrong word",
    "mixed_sentiment": "the review contains both praise and complaint",
    "dialect_arabizi": "Egyptian dialect, Arabizi or code-switching the model mishandles",
    "very_short": "a few words with no context",
    "subtle_wording": "the sentiment is carried by understated or literary wording the "
                      "bag-of-words model does not weight",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="transformer",
                        help="which predictions_<model>_val.csv to read")
    parser.add_argument("--limit", type=int, default=0,
                        help="0 writes every misclassified validation review")
    args = parser.parse_args()

    reviews = pd.read_csv(PROCESSED / "reviews.csv")
    val = reviews[reviews["split"] == "val"].set_index("id")
    predictions = pd.read_csv(OUTPUTS / f"predictions_{args.model}_val.csv")

    errors = predictions[predictions["true_label"] != predictions["predicted_label"]].copy()
    errors = errors.sort_values("confidence", ascending=False)
    if args.limit:
        errors = errors.head(args.limit)

    errors["text"] = [redact_pii(" ".join(str(val.loc[row.review_id, "text"]).split()))[:200]
                      for row in errors.itertuples()]
    errors = errors.rename(columns={"review_id": "review_id",
                                    "predicted_label": "predicted_label"})
    errors["error_type"] = ""
    columns = ["review_id", "text", "language", "true_label", "predicted_label",
               "confidence", "error_type"]
    errors[columns].to_csv(ROOT / "error_analysis.csv", index=False, encoding="utf-8-sig")
    (OUTPUTS / "error_type_definitions.json").write_text(
        json.dumps(ERROR_TYPES, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"{len(errors)} misclassified validation reviews written to error_analysis.csv")
    print(errors["language"].value_counts().to_string())
    print(errors.groupby(["language", "true_label"]).size().to_string())


if __name__ == "__main__":
    main()
