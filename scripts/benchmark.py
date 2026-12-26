import json
import platform
import time
from pathlib import Path

from src.config import load_config
from src.train import load, make_pipeline


def main():
    cfg = load_config()
    choice = json.loads(Path("reports/cv_comparison.json").read_text(encoding="utf-8"))
    variant = choice["chosen_model"].removeprefix("tfidf_logistic_")
    train, val = load(cfg, "train"), load(cfg, "val")
    model = make_pipeline(cfg, variant)
    start = time.perf_counter()
    model.fit(train["text"], train["label"])
    fit_seconds = time.perf_counter() - start
    texts = val["text"].iloc[:100].tolist()
    model.predict(texts)
    start = time.perf_counter()
    for text in texts:
        model.predict([text])
    elapsed = time.perf_counter() - start
    result = {"model": choice["chosen_model"], "platform": platform.platform(),
              "processor": platform.processor(), "fit_seconds": fit_seconds,
              "single_review_ms_mean": elapsed * 1000 / len(texts),
              "validation_reviews": len(texts)}
    Path("outputs").mkdir(exist_ok=True)
    Path("outputs/cpu_benchmark.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
