"""Score review text from the command line. python predict.py "Delivery was fast and the box was sealed" python predict.py --file reviews.txt # one review per line"""
import argparse
import json
import os
import sys

import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import load_config
from src import preprocess

MODEL_PATH = "models/reviewpulse.joblib"


def train_and_save(cfg):
    """Fit the chosen variant on train+val and save it. Called by predict.py when no saved model exists, so a fresh clone can score without a separate step."""
    import joblib
    from src.train import load, make_pipeline
    train, val = load(cfg, "train"), load(cfg, "val")
    from pathlib import Path
    choice = json.loads(Path("reports/cv_comparison.json").read_text(encoding="utf-8"))
    variant = choice["chosen_model"].removeprefix("tfidf_logistic_")
    fit_df = pd.concat([train, val], ignore_index=True)
    pipe = make_pipeline(cfg, variant)
    pipe.fit(fit_df["text"], fit_df["label"])
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump({"pipeline": pipe, "variant": variant}, MODEL_PATH)
    return pipe, variant


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="*", help="review text")
    ap.add_argument("--file", help="file with one review per line")
    args = ap.parse_args()
    docs = list(args.text)
    if args.file:
        with open(args.file, encoding="utf-8") as fh:
            docs += [line.strip() for line in fh if line.strip()]
    if not docs:
        ap.error("give review text or --file")

    cfg = load_config()
    if os.path.exists(MODEL_PATH):
        import joblib
        saved = joblib.load(MODEL_PATH)
        pipe, variant = saved["pipeline"], saved["variant"]
    else:
        pipe, variant = train_and_save(cfg)

    proba = pipe.predict_proba(docs)
    classes = list(pipe.classes_)
    for doc, row in zip(docs, proba):
        best = int(row.argmax())
        top = float(row[best])
        print(json.dumps({"label": classes[best],
                          "probabilities": {c: round(float(p), 4) for c, p in zip(classes, row)},
                          "low_confidence": top < 0.5,
                          "warning": "low confidence, review by hand" if top < 0.5 else None,
                          "model": variant, "text": doc}, ensure_ascii=False))


if __name__ == "__main__":
    main()
