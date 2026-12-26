import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from src.config import load_config
from src.negation import NegationNormalizer
from src.train import LABELS, load, make_pipeline


def main():
    cfg = load_config()
    choice = json.loads(Path("reports/cv_comparison.json").read_text(encoding="utf-8"))
    variant = choice["chosen_model"].removeprefix("tfidf_logistic_")
    train, val = load(cfg, "train"), load(cfg, "val")
    baseline = make_pipeline(cfg, variant)
    if variant != "arabic_norm":
        raise ValueError("This experiment expects the Arabic-normalized word baseline")
    experiment = make_pipeline(cfg, variant)
    experiment.set_params(prep=NegationNormalizer())
    baseline.fit(train["text"], train["label"])
    experiment.fit(train["text"], train["label"])
    base_pred = baseline.predict(val["text"])
    new_pred = experiment.predict(val["text"])
    y = val["label"].to_numpy()
    score = lambda a, b: f1_score(a, b, labels=LABELS, average="macro", zero_division=0)
    rng = np.random.default_rng(42)
    diffs = []
    for _ in range(cfg.bootstrap["n_resamples"]):
        idx = rng.integers(0, len(y), len(y))
        diffs.append(score(y[idx], new_pred[idx]) - score(y[idx], base_pred[idx]))
    result = {
        "split": "validation",
        "training_rows": len(train),
        "validation_rows": len(val),
        "baseline_variant": variant,
        "baseline_macro_f1": float(score(y, base_pred)),
        "negation_macro_f1": float(score(y, new_pred)),
        "baseline_accuracy": float(accuracy_score(y, base_pred)),
        "negation_accuracy": float(accuracy_score(y, new_pred)),
        "difference": float(score(y, new_pred) - score(y, base_pred)),
        "paired_bootstrap_ci": np.percentile(diffs, [2.5, 97.5]).tolist(),
        "per_language": {},
    }
    for lang in sorted(val["language"].unique()):
        mask = (val["language"] == lang).to_numpy()
        result["per_language"][lang] = {
            "n": int(mask.sum()),
            "baseline_macro_f1": float(score(y[mask], base_pred[mask])),
            "negation_macro_f1": float(score(y[mask], new_pred[mask])),
        }
    Path("reports/negation_experiment.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    lo, hi = result["paired_bootstrap_ci"]
    lines = [
        "# Negation experiment", "",
        "The manual error review suggested marking the next two words after a negator. "
        "The rule covers a small English and Arabic list and stops at selected contrast words. "
        "Both models were fitted on the same training rows and evaluated on validation only.", "",
        "| Model | Validation macro F1 | Accuracy |", "| --- | --- | --- |",
        f"| Baseline | {result['baseline_macro_f1']:.4f} | {result['baseline_accuracy']:.4f} |",
        f"| Negation marking | {result['negation_macro_f1']:.4f} | {result['negation_accuracy']:.4f} |", "",
        f"Macro F1 difference: {result['difference']:+.4f}, paired bootstrap 95% interval "
        f"[{lo:.4f}, {hi:.4f}].", "",
        "This is exploratory because the same validation errors informed the rule. "
        "The result does not establish an improvement on new data. The CV-selected baseline "
        "remains the selected model. No test rows were used in this experiment.", "",
    ]
    for lang, values in result["per_language"].items():
        lines.append(f"- {lang} (n={values['n']}): baseline {values['baseline_macro_f1']:.4f}, "
                     f"negation {values['negation_macro_f1']:.4f}.")
    Path("reports/negation_experiment.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
