import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, f1_score)

from src.config import load_config
from src.train import LABELS, SEED, load


def main():
    cfg = load_config()
    train, val, test = load(cfg, "train"), load(cfg, "val"), load(cfg, "test")
    baseline = pd.read_csv(cfg.path("predictions"))
    transformer = pd.read_csv("reports/test_predictions_transformer.csv")
    if not baseline["text"].equals(transformer["text"]) or not baseline["label"].equals(transformer["true_label"]):
        raise ValueError("The saved test predictions do not align")
    dummy = DummyClassifier(strategy="stratified", random_state=SEED)
    dummy.fit(np.zeros((len(train) + len(val), 1)), pd.concat([train, val])["label"])
    dummy_pred = dummy.predict(np.zeros((len(test), 1)))
    models = {
        "Stratified dummy": dummy_pred,
        "TF-IDF": baseline["predicted"].to_numpy(),
        "Multilingual transformer": transformer["predicted_label"].to_numpy(),
    }
    y = baseline["label"].to_numpy()
    out = Path("outputs")
    out.mkdir(exist_ok=True)
    summary, details = [], []
    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(1, len(models), figsize=(13, 4))
    for ax, (name, pred) in zip(axes, models.items()):
        scores = []
        for _ in range(cfg.bootstrap["n_resamples"]):
            idx = rng.integers(0, len(y), len(y))
            scores.append(f1_score(y[idx], pred[idx], labels=LABELS, average="macro", zero_division=0))
        lo, hi = np.percentile(scores, [2.5, 97.5])
        summary.append({"model": name, "n": len(y), "accuracy": accuracy_score(y, pred),
                        "macro_f1": f1_score(y, pred, labels=LABELS, average="macro"),
                        "ci_low": lo, "ci_high": hi})
        for lang in ["all", *sorted(baseline["language"].unique())]:
            mask = np.ones(len(y), dtype=bool) if lang == "all" else (baseline["language"] == lang).to_numpy()
            report = classification_report(y[mask], pred[mask], labels=LABELS, output_dict=True, zero_division=0)
            for label in LABELS:
                details.append({"model": name, "language": lang, "class": label, **report[label]})
        cm = confusion_matrix(y, pred, labels=LABELS)
        ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(name)
    fig.tight_layout()
    fig.savefig(out / "confusion_matrices.png", dpi=150)
    plt.close(fig)
    pd.DataFrame(summary).to_csv(out / "results_table.csv", index=False)
    pd.DataFrame(details).to_csv(out / "results_by_class_language.csv", index=False)
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
