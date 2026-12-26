"""Three-class bilingual sentiment: preprocessing ablation, cross-validation, one test pass."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from src import preprocess
from src.config import load_config

SEED = 42
LABELS = ["negative", "neutral", "positive"]


def load(cfg, split):
    """Read one processed split and return it with text as clean strings."""
    df = pd.read_csv(cfg.path(split))
    df["text"] = df["text"].fillna("").astype(str)
    return df


def make_pipeline(cfg, variant):
    """Build the preprocessing plus TF-IDF plus logistic regression pipeline."""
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
    """Macro F1 and accuracy for each language in the frame."""
    out = {}
    for lang in sorted(df["language"].unique()):
        mask = (df["language"] == lang).values
        out[lang] = {"n": int(mask.sum()),
                     "macro_f1": float(f1_score(y_true[mask], y_pred[mask], average="macro")),
                     "accuracy": float(accuracy_score(y_true[mask], y_pred[mask]))}
    return out


def main():
    cfg = load_config()
    train, val, test = load(cfg, "train"), load(cfg, "val"), load(cfg, "test")
    os.makedirs(os.path.dirname(cfg.path("metrics")), exist_ok=True)

    ablation = []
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
    choice = json.loads(Path("reports/cv_comparison.json").read_text(encoding="utf-8"))
    best_variant = choice["chosen_model"].removeprefix("tfidf_logistic_")
    print("chosen variant:", best_variant, flush=True)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    fold_scores = []
    for tr, te in cv.split(train["text"], train["label"]):
        fold = make_pipeline(cfg, best_variant)
        fold.fit(train["text"].iloc[tr], train["label"].iloc[tr])
        fold_scores.append(float(f1_score(train["label"].iloc[te],
                                          fold.predict(train["text"].iloc[te]),
                                          average="macro")))
    print("cv folds:", [round(s, 4) for s in fold_scores], flush=True)

    fit_df = pd.concat([train, val], ignore_index=True)
    final = make_pipeline(cfg, best_variant)
    final.fit(fit_df["text"], fit_df["label"])
    pred = final.predict(test["text"])
    y_true = test["label"].values

    dummy = DummyClassifier(strategy="stratified", random_state=SEED)
    dummy.fit(fit_df["text"], fit_df["label"])
    dummy_pred = dummy.predict(test["text"])

    prec, rec, f1, support = precision_recall_fscore_support(y_true, pred, labels=LABELS)
    cm = confusion_matrix(y_true, pred, labels=LABELS)

    rng = np.random.default_rng(SEED)
    n = len(y_true)
    boots, diffs = [], []
    for _ in range(cfg.bootstrap["n_resamples"]):
        idx = rng.integers(0, n, n)
        boots.append(f1_score(y_true[idx], pred[idx], average="macro"))
        diffs.append(f1_score(y_true[idx], pred[idx], average="macro")
                     - f1_score(y_true[idx], dummy_pred[idx], average="macro"))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    dlo, dhi = np.percentile(diffs, [2.5, 97.5])
    language_ci = {}
    for language in sorted(set(test["language"])):
        mask = (test["language"] == language).values
        y_lang, p_lang = y_true[mask], pred[mask]
        draws = []
        for _ in range(cfg.bootstrap["n_resamples"]):
            idx = rng.integers(0, len(y_lang), len(y_lang))
            draws.append(f1_score(y_lang[idx], p_lang[idx], average="macro"))
        language_ci[language] = [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]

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
            "bootstrap_n_resamples": int(cfg.bootstrap["n_resamples"]),
            "bootstrap_ci_by_language": language_ci,
            "dummy_macro_f1": float(f1_score(y_true, dummy_pred, average="macro")),
            "difference_vs_dummy": float(f1_score(y_true, pred, average="macro")
                                         - f1_score(y_true, dummy_pred, average="macro")),
            "difference_ci": [float(dlo), float(dhi)],
            "per_language": per_language(test, y_true, pred),
            "per_class": {lab: {"precision": float(prec[i]), "recall": float(rec[i]),
                                "f1": float(f1[i]), "support": int(support[i])}
                          for i, lab in enumerate(LABELS)},
            "confusion_matrix": {"labels": LABELS, "matrix": cm.tolist()},
            "classification_report": classification_report(y_true, pred, labels=LABELS,
                                                           output_dict=True, digits=4),
        },
        "rows": {"train": len(train), "val": len(val), "test": len(test), "fit": len(fit_df)},
    }
    json.dump(metrics, open(cfg.path("metrics"), "w"), indent=1)

    test_out = test.copy()
    test_out["predicted"] = pred
    test_out.to_csv(cfg.path("predictions"), index=False)

    print("test macro f1", round(metrics["test"]["macro_f1"], 4),
          "acc", round(metrics["test"]["accuracy"], 4),
          "ci", [round(x, 4) for x in metrics["test"]["bootstrap_ci"]])
    print("difference vs dummy", round(metrics["test"]["difference_vs_dummy"], 4),
          "ci", [round(x, 4) for x in metrics["test"]["difference_ci"]])
    print(json.dumps(metrics["test"]["per_language"], indent=1))
    print("confusion", cm.tolist())


if __name__ == "__main__":
    main()
