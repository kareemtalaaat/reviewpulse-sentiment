"""Measure single-review latency and model size for the two approaches.

The report has to compare latency, so the number comes from a script rather
than from an impression.  Each model is timed on the same 40 held-out reviews,
one review at a time, after a warm-up call; the first call is excluded because
it pays for lazy initialisation.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from predict import BaselinePredictor, TransformerPredictor

ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
MODELS = ROOT / "models"
ROWS = 40


def timed(predictor, texts: list[str]) -> dict:
    predictor.predict(texts[0])                       # warm-up, not measured
    durations = []
    for text in texts[:ROWS]:
        started = time.perf_counter()
        predictor.predict(text)
        durations.append(time.perf_counter() - started)
    return {
        "rows": len(durations),
        "mean_ms": round(float(np.mean(durations)) * 1000, 1),
        "median_ms": round(float(np.median(durations)) * 1000, 1),
        "p95_ms": round(float(np.percentile(durations, 95)) * 1000, 1),
    }


def folder_size_mb(folder: Path) -> float:
    return round(sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()) / 1e6, 1)


def main() -> None:
    reviews = pd.read_csv(PROCESSED / "reviews.csv")
    texts = reviews[reviews["split"] == "test"]["text"].tolist()

    transformer = TransformerPredictor(MODELS / "distilmbert-final")
    baseline = BaselinePredictor("tfidf_word")

    result = {
        "hardware": "1 vCPU, CPU only, no GPU",
        "transformer": timed(transformer, texts),
        "baseline": timed(baseline, texts),
        "model_size_mb": {
            "transformer": folder_size_mb(MODELS / "distilmbert-final"),
            "baseline": round(sum((MODELS / f"baseline_{n}.joblib").stat().st_size
                                  for n in ["dummy", "tfidf_word", "tfidf_char"]) / 1e6, 1),
        },
    }
    (OUTPUTS / "latency.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
