"""Five-fold cross-validation on the training split: the dummy, each baseline, and the choice."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

from src.config import load_config
from src.train import SEED, load, make_pipeline

FOLDS = 5


def candidates(cfg):
    """Every model that goes into the comparison, the two dummies included."""
    models = {
        "dummy_most_frequent": DummyClassifier(strategy="most_frequent"),
        "dummy_stratified": DummyClassifier(strategy="stratified", random_state=SEED),
    }
    for variant in cfg.features["variants"]:
        models[f"tfidf_logistic_{variant}"] = make_pipeline(cfg, variant)
    return models


def evaluate(model, texts, labels, folds):
    """Cross-validate one model and return accuracy and macro F1 per fold."""
    accuracy, macro_f1 = [], []
    for train_idx, valid_idx in folds:
        model.fit(texts[train_idx], labels[train_idx])
        predicted = model.predict(texts[valid_idx])
        accuracy.append(accuracy_score(labels[valid_idx], predicted))
        macro_f1.append(f1_score(labels[valid_idx], predicted, average="macro"))
    return accuracy, macro_f1


def main():
    """Run the comparison, write the table, and name the model the CV picks."""
    cfg = load_config()
    train = load(cfg, "train")
    texts = train[cfg.data["text_column"]].to_numpy()
    labels = train[cfg.data["label_column"]].to_numpy()
    splitter = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    folds = list(splitter.split(texts, labels))

    rows = []
    for name, model in candidates(cfg).items():
        accuracy, macro_f1 = evaluate(model, texts, labels, folds)
        rows.append({
            "model": name,
            "accuracy_mean": float(np.mean(accuracy)),
            "accuracy_std": float(np.std(accuracy)),
            "macro_f1_mean": float(np.mean(macro_f1)),
            "macro_f1_std": float(np.std(macro_f1)),
            "folds": FOLDS,
            "n_train_rows": int(len(train)),
        })
        print(f"{name:28s} accuracy {np.mean(accuracy):.4f} ± {np.std(accuracy):.4f} | "
              f"macro F1 {np.mean(macro_f1):.4f} ± {np.std(macro_f1):.4f}")

    table = pd.DataFrame(rows).sort_values("macro_f1_mean", ascending=False)
    Path("reports").mkdir(exist_ok=True)
    table.to_csv("reports/cv_comparison.csv", index=False)
    best = table.iloc[0]
    payload = {
        "folds": FOLDS,
        "seed": SEED,
        "n_train_rows": int(len(train)),
        "chosen_model": best["model"],
        "chosen_macro_f1": float(best["macro_f1_mean"]),
        "table": rows,
    }
    Path("reports/cv_comparison.json").write_text(json.dumps(payload, indent=1))
    print(f"\nchosen by CV macro F1: {best['model']} at {best['macro_f1_mean']:.4f}")
    write_blocks(table, best)


def table_markdown(table):
    """Render the comparison as the markdown table both documents carry."""
    lines = [
        "| Model | Accuracy (mean ± sd) | Macro F1 (mean ± sd) |",
        "| --- | --- | --- |",
    ]
    for _, row in table.iterrows():
        lines.append(
            f"| {row['model']} | {row['accuracy_mean']:.4f} ± {row['accuracy_std']:.4f} | "
            f"{row['macro_f1_mean']:.4f} ± {row['macro_f1_std']:.4f} |"
        )
    lines.append("")
    lines.append(
        f"Five stratified folds on the {int(table['n_train_rows'].iloc[0]):,} training rows, seed 42, "
        f"accuracy and macro F1 both reported. The model is chosen from this table alone: "
        f"**{table.iloc[0]['model']}** at macro F1 {table.iloc[0]['macro_f1_mean']:.4f}. The test set is "
        f"not used for the choice."
    )
    return "\n".join(lines)


def write_blocks(table, best):
    """Rewrite the generated comparison block in the documents that carry it."""
    body = table_markdown(table)
    for name in ["README.md", "REPORT.md"]:
        path = Path(name)
        if not path.exists():
            continue
        text = path.read_text()
        start, end = "<!-- cv:begin -->", "<!-- cv:end -->"
        if start not in text or end not in text:
            continue
        head, rest = text.split(start, 1)
        _, tail = rest.split(end, 1)
        path.write_text(f"{head}{start}\n{body}\n{end}{tail}")


if __name__ == "__main__":
    main()
