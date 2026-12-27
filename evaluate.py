"""Score every model on one split and save the comparison.

The validation split is used for every decision (transformer input, checkpoint,
improvement).  The test split is scored once, after those decisions, and the
script records that it happened so a second scoring has to be asked for
explicitly with --force.

Metrics per model: accuracy, per-class precision/recall/F1/support, macro and
weighted averages, a confusion matrix image, and macro F1 per language with
the number of reviews in each slice.  Every model is scored on exactly the same
rows.  Invalid outputs (a prediction outside the three labels) would be counted
as errors, not dropped; the code asserts that no such prediction exists.

Outputs
-------
outputs/results_table_<split>.csv
outputs/classification_report_<model>_<split>.{txt,csv}
outputs/confusion_matrix_<model>_<split>.png
outputs/predictions_<model>_<split>.csv     ids and probabilities only, no text
outputs/bootstrap_<split>.json              transformer vs best baseline
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score)
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from preprocessing import clean_text

ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
MODELS = ROOT / "models"
LABELS = ["negative", "neutral", "positive"]
SEED = 42
TRANSFORMER_RUN = "distilmbert-final"


# ------------------------------------------------------------------ models ---
def baseline_predictions(split: pd.DataFrame, name: str) -> tuple[np.ndarray, np.ndarray]:
    pipeline = joblib.load(MODELS / f"baseline_{name}.joblib")
    text = split["text"].map(clean_text)
    proba = pipeline.predict_proba(text)
    return pipeline.classes_[proba.argmax(axis=1)], proba.max(axis=1)


def transformer_predictions(split: pd.DataFrame, run: str = TRANSFORMER_RUN):
    folder = MODELS / run
    config = json.loads((folder / "labels.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(str(folder))
    model = AutoModelForSequenceClassification.from_pretrained(str(folder))
    model.eval()
    torch.set_num_threads(1)
    text = split["text"] if config["input"] == "raw" else split["text"].map(clean_text)
    preds, confidences = [], []
    with torch.no_grad():
        for start in range(0, len(text), 32):
            batch = list(text[start:start + 32])
            encoded = tokenizer(batch, truncation=True, max_length=config["max_length"],
                                padding=True, return_tensors="pt")
            logits = model(**encoded).logits
            proba = torch.softmax(logits, dim=-1).numpy()
            preds.extend(proba.argmax(axis=1))
            confidences.extend(proba.max(axis=1))
    label_names = np.array(config["labels"])
    return label_names[np.array(preds)], np.array(confidences)


def collect(split_name: str, models: list[str]) -> dict:
    reviews = pd.read_csv(PROCESSED / "reviews.csv")
    split = reviews[reviews["split"] == split_name].reset_index(drop=True)
    results = {}
    for name in models:
        if name == "transformer":
            pred, conf = transformer_predictions(split)
        else:
            pred, conf = baseline_predictions(split, name)
        assert set(pred).issubset(set(LABELS)), "invalid label predicted"
        results[name] = {"pred": pred, "confidence": conf}
    return {"split": split, "results": results}


# ----------------------------------------------------------------- metrics ---
def save_report(split: pd.DataFrame, pred: np.ndarray, name: str, split_name: str) -> dict:
    report_text = classification_report(split["label"], pred, labels=LABELS, digits=4,
                                        zero_division=0)
    (OUTPUTS / f"classification_report_{name}_{split_name}.txt").write_text(
        report_text, encoding="utf-8")
    report_dict = classification_report(split["label"], pred, labels=LABELS, digits=4,
                                        zero_division=0, output_dict=True)
    pd.DataFrame(report_dict).transpose().to_csv(
        OUTPUTS / f"classification_report_{name}_{split_name}.csv", encoding="utf-8")

    matrix = confusion_matrix(split["label"], pred, labels=LABELS)
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(matrix, cmap="Blues")
    for (row, col), value in np.ndenumerate(matrix):
        ax.text(col, row, str(value), ha="center", va="center",
                color="white" if value > matrix.max() / 2 else "black")
    ax.set_xticks(range(3), LABELS, rotation=45)
    ax.set_yticks(range(3), LABELS)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"{name} ({split_name})")
    fig.tight_layout()
    fig.savefig(OUTPUTS / f"confusion_matrix_{name}_{split_name}.png", dpi=150)
    plt.close(fig)

    row = {
        "model": name,
        "split": split_name,
        "rows": int(len(split)),
        "accuracy": round(accuracy_score(split["label"], pred), 4),
        "macro_f1": round(f1_score(split["label"], pred, average="macro"), 4),
        "weighted_f1": round(f1_score(split["label"], pred, average="weighted"), 4),
    }
    for language in ["ar", "en"]:
        mask = (split["language"] == language).to_numpy()
        row[f"macro_f1_{language}"] = round(
            f1_score(split["label"][mask], pred[mask], average="macro"), 4)
        row[f"rows_{language}"] = int(mask.sum())
    for label in LABELS:
        row[f"f1_{label}"] = round(float(report_dict[label]["f1-score"]), 4)
    return row


def paired_bootstrap(split: pd.DataFrame, pred_a: np.ndarray, pred_b: np.ndarray,
                     n_resamples: int = 1000, seed: int = SEED) -> dict:
    """95% interval of the macro-F1 difference (a - b) on the same resampled rows."""
    truth = split["label"].to_numpy()
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = rng.integers(0, len(truth), len(truth))
        diffs[i] = (f1_score(truth[idx], pred_a[idx], average="macro")
                    - f1_score(truth[idx], pred_b[idx], average="macro"))
    return {
        "n_resamples": n_resamples,
        "seed": seed,
        "observed_difference": round(float(f1_score(truth, pred_a, average="macro")
                                           - f1_score(truth, pred_b, average="macro")), 4),
        "mean_difference": round(float(diffs.mean()), 4),
        "ci_lower": round(float(np.percentile(diffs, 2.5)), 4),
        "ci_upper": round(float(np.percentile(diffs, 97.5)), 4),
        "share_below_zero": round(float((diffs < 0).mean()), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--models", nargs="+",
                        default=["dummy", "tfidf_word", "tfidf_char", "transformer"])
    parser.add_argument("--force", action="store_true",
                        help="score the test split again (verification only)")
    args = parser.parse_args()

    marker = OUTPUTS / "test_scored_once.json"
    if args.split == "test":
        if marker.exists() and not args.force:
            print(f"{marker} exists: the test split was already scored at "
                  f"{json.loads(marker.read_text())['scored_at']}. "
                  "Re-run with --force only to verify the recorded numbers.")
            return

    collected = collect(args.split, args.models)
    split, results = collected["split"], collected["results"]

    rows = []
    for name, payload in results.items():
        rows.append(save_report(split, payload["pred"], name, args.split))
        pd.DataFrame({
            "review_id": split["id"],
            "language": split["language"],
            "true_label": split["label"],
            "predicted_label": payload["pred"],
            "confidence": np.round(payload["confidence"], 4),
        }).to_csv(OUTPUTS / f"predictions_{name}_{args.split}.csv", index=False,
                  encoding="utf-8")
    table = pd.DataFrame(rows)
    table.to_csv(OUTPUTS / f"results_table_{args.split}.csv", index=False, encoding="utf-8")

    best_baseline = json.loads((OUTPUTS / "baseline_selection.json").read_text())["selected"]
    bootstrap = {}
    if "transformer" in results:
        bootstrap["overall"] = paired_bootstrap(split, results["transformer"]["pred"],
                                                results[best_baseline]["pred"])
        arabic = split["language"] == "ar"
        bootstrap["arabic"] = paired_bootstrap(
            split[arabic].reset_index(drop=True),
            results["transformer"]["pred"][arabic.to_numpy()],
            results[best_baseline]["pred"][arabic.to_numpy()])
        bootstrap["transformer"] = "transformer"
        bootstrap["baseline"] = best_baseline
        (OUTPUTS / f"bootstrap_{args.split}.json").write_text(
            json.dumps(bootstrap, indent=2), encoding="utf-8")

    if args.split == "test" and not marker.exists():
        marker.write_text(json.dumps({"scored_at": time.strftime("%Y-%m-%d %H:%M:%S")}),
                          encoding="utf-8")

    print(table.to_string(index=False))
    if bootstrap:
        print(json.dumps(bootstrap, indent=2))


if __name__ == "__main__":
    main()
