"""Build and compare the dummy and TF-IDF baselines.

Every model is a scikit-learn pipeline whose vectorizer is fitted inside the
pipeline, so a fold's vectorizer only ever sees that fold's training rows.
The comparison uses 5-fold cross-validation on the training split only; the
validation split is kept for the transformer and the improvement experiment,
and the test split is not opened here at all.

Selection rule (fixed before the run, and the reason for it is in the README):
the highest mean cross-validated macro F1 wins; if the top two are within one
standard deviation of each other the simpler, cheaper model is chosen, because
a difference that small is not evidence.

Outputs
-------
outputs/baseline_cv.csv            per-fold accuracy and macro F1 for each model
outputs/baseline_selection.json    means, standard deviations and the choice
models/baseline_<name>.joblib      fitted on the full training split
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from preprocessing import clean_text

ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
MODELS = ROOT / "models"
SEED = 42


def build_models() -> dict[str, Pipeline]:
    """The three required models.  Word and character n-grams are both
    logistic regression, so the comparison isolates the tokenisation."""
    return {
        "dummy": Pipeline([
            ("clf", DummyClassifier(strategy="most_frequent")),
        ]),
        "tfidf_word": Pipeline([
            ("vec", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                    strip_accents=None, lowercase=False)),
            ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=SEED)),
        ]),
        "tfidf_char": Pipeline([
            ("vec", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                                    sublinear_tf=True, lowercase=False)),
            ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=SEED)),
        ]),
    }


def cross_validate_models(train: pd.DataFrame) -> pd.DataFrame:
    """5-fold stratified CV on the training split, accuracy and macro F1."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for name, pipeline in build_models().items():
        scores = cross_validate(pipeline, train["clean_text"], train["label"], cv=cv,
                                scoring=["accuracy", "f1_macro"], n_jobs=1, error_score="raise")
        for fold, (acc, f1) in enumerate(zip(scores["test_accuracy"], scores["test_f1_macro"]), 1):
            rows.append({"model": name, "fold": fold, "accuracy": acc, "macro_f1": f1})
    return pd.DataFrame(rows)


def choose_best(cv_df: pd.DataFrame) -> dict:
    """Apply the pre-declared selection rule to the CV results."""
    stats = (cv_df.groupby("model")["macro_f1"]
             .agg(["mean", "std"]).sort_values("mean", ascending=False))
    order = ["dummy", "tfidf_word", "tfidf_char"]           # cheapest first
    best_name = stats.index[0]
    best_mean, best_std = stats.loc[best_name, "mean"], stats.loc[best_name, "std"]
    chosen = best_name
    within = [m for m in stats.index
              if m != "dummy" and best_mean - stats.loc[m, "mean"] <= best_std]
    if best_name != "dummy" and len(within) > 1:
        chosen = sorted(within, key=order.index)[0]
    return {
        "cv_mean_macro_f1": {k: round(float(v), 4) for k, v in stats["mean"].items()},
        "cv_std_macro_f1": {k: round(float(v), 4) for k, v in stats["std"].items()},
        "top_by_mean": best_name,
        "within_one_std": within,
        "selected": chosen,
        "rule": "highest mean macro F1; if the top two are within one standard deviation, "
                "the cheaper model wins",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--negation-marking", action="store_true",
                        help="clean with negation-scope marking (used by improve.py)")
    parser.add_argument("--tag", default="", help="suffix for the output files")
    args = parser.parse_args()

    OUTPUTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    reviews = pd.read_csv(PROCESSED / "reviews.csv")
    train = reviews[reviews["split"] == "train"].reset_index(drop=True)
    train["clean_text"] = train["text"].map(
        lambda t: clean_text(t, mark_negation=args.negation_marking))

    cv_df = cross_validate_models(train)
    cv_df.to_csv(OUTPUTS / f"baseline_cv{args.tag}.csv", index=False, encoding="utf-8")
    selection = choose_best(cv_df)
    (OUTPUTS / f"baseline_selection{args.tag}.json").write_text(
        json.dumps(selection, indent=2), encoding="utf-8")

    for name, pipeline in build_models().items():
        pipeline.fit(train["clean_text"], train["label"])
        joblib.dump(pipeline, MODELS / f"baseline_{name}{args.tag}.joblib")

    print(cv_df.groupby("model")[["accuracy", "macro_f1"]].agg(["mean", "std"]).round(4).to_string())
    print(json.dumps(selection, indent=2))


if __name__ == "__main__":
    main()
