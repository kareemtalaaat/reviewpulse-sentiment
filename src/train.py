"""Baselines, preprocessing ablation, and one pass over the test set.

Discipline: the ablation and the model choice are decided on the validation split.
The test set is scored once, at the end, for the chosen variant and for two dummy
baselines, and the numbers in reports/metrics.json are exactly what that produced.
"""
import json
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_recall_fscore_support)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from src.config import load_config
from src import preprocess

SEED = 42
LABELS = ["negative", "positive"]


def load(cfg, split):
    df = pd.read_csv(cfg.path(split))
    df["text"] = df["text"].fillna("").astype(str)
    return df


def make_pipeline(cfg, variant):
    if variant == "raw":
        steps, vec = [], TfidfVectorizer(ngram_range=tuple(cfg.features["word_ngram_range"]),
                                         min_df=cfg.features["min_df"],
                                         max_features=cfg.features["max_features"],
                                         sublinear_tf=True)
    elif variant == "clean":
        steps, vec = ["clean"], TfidfVectorizer(
            ngram_range=tuple(cfg.features["word_ngram_range"]),
            min_df=cfg.features["min_df"], max_features=cfg.features["max_features"],
            sublinear_tf=True)
    elif variant == "arabic_norm":
        steps, vec = ["clean", "arabic_norm"], TfidfVectorizer(
            ngram_range=tuple(cfg.features["word_ngram_range"]),
            min_df=cfg.features["min_df"], max_features=cfg.features["max_features"],
            sublinear_tf=True)
    elif variant == "char_ngrams":
        steps, vec = ["clean", "arabic_norm"], TfidfVectorizer(
            analyzer="char_wb", ngram_range=tuple(cfg.features["char_ngram_range"]),
            min_df=cfg.features["min_df"], max_features=cfg.features["max_features"],
            sublinear_tf=True)
    else:
        raise ValueError(variant)
    clf = LogisticRegression(C=cfg.model["C"], max_iter=cfg.model["max_iter"],
                             class_weight=cfg.model["class_weight"])
    prep = preprocess.TextNormalizer(steps) if steps else "passthrough"
    return Pipeline([("prep", prep), ("tfidf", vec), ("clf", clf)])


def per_language(df, y_true, y_pred):
    out = {}
    for lang in sorted(df["language"].unique()):
        mask = (df["language"] == lang).values
        out[lang] = {
            "n": int(mask.sum()),
            "macro_f1": float(f1_score(y_true[mask], y_pred[mask], average="macro")),
            "accuracy": float(accuracy_score(y_true[mask], y_pred[mask])),
        }
    return out


def main():
    cfg = load_config()
    train, val, test = load(cfg, "train"), load(cfg, "val"), load(cfg, "test")
    os.makedirs(os.path.dirname(cfg.path("metrics")), exist_ok=True)

    # --- 1. preprocessing ablation, decided on validation macro F1 -------------
    force = "--force" in sys.argv
    cv_path = os.path.join(os.path.dirname(cfg.path("metrics")), "cv.json")
    ablation = []
    if os.path.exists(cfg.path("ablation")) and not force:
        ablation_df = pd.read_csv(cfg.path("ablation"))
        print("reusing", cfg.path("ablation"), flush=True)
    else:
      for variant in cfg.features["variants"]:
        pipe = make_pipeline(cfg, variant)
        pipe.fit(train["text"], train["label"])
        pred = pipe.predict(val["text"])
        row = {"variant": variant,
               "val_macro_f1": float(f1_score(val["label"], pred, average="macro")),
               "val_accuracy": float(accuracy_score(val["label"], pred))}
        row.update({f"val_macro_f1_{k}": v["macro_f1"]
                    for k, v in per_language(val, val["label"].values, pred).items()})
        ablation.append(row)
        print(json.dumps(row), flush=True)
      ablation_df = pd.DataFrame(ablation).sort_values("val_macro_f1", ascending=False)
      ablation_df.to_csv(cfg.path("ablation"), index=False)
    best_variant = ablation_df.iloc[0]["variant"]
    print("chosen variant:", best_variant, flush=True)

    # --- 2. CV macro F1 on the training data only -----------------------------
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    fold_scores = []
    if os.path.exists(cv_path) and not force:
        fold_scores = json.load(open(cv_path))["fold_scores"]
        print("reusing", cv_path, flush=True)
    for tr, te in ([] if fold_scores else cv.split(train["text"], train["label"], groups=None)):
        fold_pipe = make_pipeline(cfg, best_variant)
        fold_pipe.fit(train["text"].iloc[tr], train["label"].iloc[tr])
        pred = fold_pipe.predict(train["text"].iloc[te])
        fold_scores.append(float(f1_score(train["label"].iloc[te], pred, average="macro")))
    print("cv macro f1 folds:", [round(s, 4) for s in fold_scores], flush=True)
    with open(cv_path, "w") as fh:
        json.dump({"variant": best_variant, "fold_scores": fold_scores}, fh, indent=1)

    # --- 3. refit on train+val, score the test set once -----------------------
    fit_df = pd.concat([train, val], ignore_index=True)
    final = make_pipeline(cfg, best_variant)
    final.fit(fit_df["text"], fit_df["label"])
    proba = final.predict_proba(test["text"])[:, list(final.classes_).index("positive")]
    pred = np.where(proba >= 0.5, "positive", "negative")
    y_true = test["label"].values

    prec, rec, f1, support = precision_recall_fscore_support(y_true, pred, labels=LABELS)
    cm = confusion_matrix(y_true, pred, labels=LABELS)
    report = classification_report(y_true, pred, labels=LABELS, output_dict=True, digits=4)

    # bootstrap CI over test rows
    rng = np.random.default_rng(SEED)
    n = len(y_true)
    boots = []
    for _ in range(cfg.bootstrap["n_resamples"]):
        idx = rng.integers(0, n, n)
        boots.append(f1_score(y_true[idx], pred[idx], average="macro"))
    lo, hi = np.percentile(boots, [(1 - cfg.bootstrap["confidence"]) / 2 * 100,
                                   (1 + cfg.bootstrap["confidence"]) / 2 * 100])

    # dummy baselines for reference
    dummies = {}
    for strategy in ("most_frequent", "stratified"):
        d = DummyClassifier(strategy=strategy, random_state=SEED)
        d.fit(fit_df["text"], fit_df["label"])
        dp = d.predict(test["text"])
        dummies[strategy] = {"macro_f1": float(f1_score(y_true, dp, average="macro")),
                             "accuracy": float(accuracy_score(y_true, dp))}

    metrics = {
        "chosen_variant": best_variant,
        "ablation": ablation_df.to_dict(orient="records"),
        "cv_macro_f1_folds": fold_scores,
        "cv_macro_f1_mean": float(np.mean(fold_scores)),
        "cv_macro_f1_std": float(np.std(fold_scores)),
        "test": {
            "n": int(n),
            "macro_f1": float(f1_score(y_true, pred, average="macro")),
            "accuracy": float(accuracy_score(y_true, pred)),
            "bootstrap_ci": [float(lo), float(hi)],
            "per_language": per_language(test, y_true, pred),
            "per_class": {lab: {"precision": float(prec[i]), "recall": float(rec[i]),
                                "f1": float(f1[i]), "support": int(support[i])}
                          for i, lab in enumerate(LABELS)},
            "confusion_matrix": {"labels": LABELS, "matrix": cm.tolist()},
            "classification_report": report,
        },
        "dummy_baselines": dummies,
        "train_rows": int(len(train)), "val_rows": int(len(val)),
        "fit_rows": int(len(fit_df)),
    }
    with open(cfg.path("metrics"), "w") as fh:
        json.dump(metrics, fh, indent=1)

    # --- 4. artefacts a reviewer can read -------------------------------------
    test_out = test.copy()
    test_out["predicted"] = pred
    test_out["p_positive"] = proba.round(6)
    test_out.to_csv(cfg.path("predictions"), index=False)
    wrong = test_out[test_out["label"] != test_out["predicted"]].copy()
    wrong["confidence"] = np.where(wrong["predicted"] == "positive",
                                   wrong["p_positive"], 1 - wrong["p_positive"])
    wrong = wrong.sort_values("confidence", ascending=False)
    wrong[["language", "source", "label", "predicted", "p_positive", "confidence", "text"]] \
        .head(200).to_csv(cfg.path("errors"), index=False)

    print(json.dumps({k: metrics[k] for k in
                      ("chosen_variant", "cv_macro_f1_mean", "cv_macro_f1_std")}, indent=1))
    print(json.dumps(metrics["test"]["per_language"], indent=1))
    print("test macro f1", round(metrics["test"]["macro_f1"], 4),
          "acc", round(metrics["test"]["accuracy"], 4),
          "ci", [round(x, 4) for x in metrics["test"]["bootstrap_ci"]])
    print("confusion", cm.tolist())
    print("dummies", dummies)
    print("errors written:", len(wrong), "of", n)


if __name__ == "__main__":
    main()
