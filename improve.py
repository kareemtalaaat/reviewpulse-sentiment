"""Test one improvement chosen from the error analysis, on the validation split.

The error analysis on the validation errors showed negation being missed:
"not good" and "مش حلو" were read as positive because the bag-of-words model
sees the adjective and not the cue.  The improvement is negation-scope marking
in the shared preprocessing function: the two tokens after a negation cue get a
NOT_ prefix, so the vectorizer can learn a separate weight for the negated
form.  Nothing else changes, and the test split is not touched.

Outputs
-------
outputs/improvement_val.csv   macro F1 before and after, per language and overall
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

from train_baselines import SEED, build_models
from preprocessing import clean_text

ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"


def main() -> None:
    reviews = pd.read_csv(PROCESSED / "reviews.csv")
    train = reviews[reviews["split"] == "train"].reset_index(drop=True)
    val = reviews[reviews["split"] == "val"].reset_index(drop=True)
    selected = json.loads((OUTPUTS / "baseline_selection.json").read_text())["selected"]

    train_plain = train["text"].map(clean_text)
    val_plain = val["text"].map(clean_text)
    train_marked = train["text"].map(lambda t: clean_text(t, mark_negation=True))
    val_marked = val["text"].map(lambda t: clean_text(t, mark_negation=True))

    model = build_models()[selected]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    rows = []
    for name, train_text, val_text in [("baseline", train_plain, val_plain),
                                       ("negation_marking", train_marked, val_marked)]:
        model.fit(train_text, train["label"])
        predictions = model.predict(val_text)
        rows.append({
            "variant": name,
            "model": selected,
            "val_accuracy": round(accuracy_score(val["label"], predictions), 4),
            "val_macro_f1": round(f1_score(val["label"], predictions, average="macro"), 4),
            "val_macro_f1_ar": round(f1_score(val.loc[val["language"] == "ar", "label"],
                                              predictions[(val["language"] == "ar").to_numpy()],
                                              average="macro"), 4),
            "val_macro_f1_en": round(f1_score(val.loc[val["language"] == "en", "label"],
                                              predictions[(val["language"] == "en").to_numpy()],
                                              average="macro"), 4),
            "cv_macro_f1_train": round(float(cross_val_score(
                build_models()[selected], train_text, train["label"], cv=cv,
                scoring="f1_macro").mean()), 4),
        })

    table = pd.DataFrame(rows)
    table.to_csv(OUTPUTS / "improvement_val.csv", index=False, encoding="utf-8")
    print(table.to_string(index=False))
    delta = table.loc[1, "val_macro_f1"] - table.loc[0, "val_macro_f1"]
    print(f"change in validation macro F1: {delta:+.4f}")


if __name__ == "__main__":
    main()
