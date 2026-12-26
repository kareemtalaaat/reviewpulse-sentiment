import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config
from src.train import LABELS, load, make_pipeline


def main():
    cfg = load_config()
    choice = json.loads(Path("reports/cv_comparison.json").read_text(encoding="utf-8"))
    variant = choice["chosen_model"].removeprefix("tfidf_logistic_")
    train, val = load(cfg, "train"), load(cfg, "val")
    model = make_pipeline(cfg, variant)
    model.fit(train["text"], train["label"])
    probabilities = model.predict_proba(val["text"])
    classes = model.classes_
    result = val.copy()
    result.insert(0, "validation_id", np.arange(len(val)))
    result["predicted_label"] = classes[probabilities.argmax(axis=1)]
    result["confidence"] = probabilities.max(axis=1)
    result = result[result["label"] != result["predicted_label"]]
    result = result.rename(columns={"label": "true_label"})
    result = result.sort_values(["confidence", "validation_id"], ascending=[False, True])
    result.to_csv("reports/validation_candidates.csv", index=False, encoding="utf-8-sig")
    print(result.groupby("language").size().to_string())


if __name__ == "__main__":
    main()
