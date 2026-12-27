"""Predict the sentiment of new reviews with the saved fine-tuned model.

The script loads the saved model and tokenizer together from the same folder,
so the tokenizer always belongs to the checkpoint it is scoring with.  It
returns a label and a confidence, and prints a warning when the confidence is
low, because a three-class model that is unsure should say so instead of
guessing quietly.

Usage
-----
    python predict.py                       # the five demo reviews below
    python predict.py --text "not good at all"
    python predict.py --model baseline      # the TF-IDF baseline instead
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from preprocessing import clean_text

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
LOW_CONFIDENCE = 0.55

DEMO_REVIEWS = [
    "المنتج وصل بسرعة والجودة ممتازة، هطلب تاني أكيد",
    "الخدمة وحشة جدا والمندوب مردش على التليفون خالص",
    "It is not good. The battery died on the first day.",
    "مش وحش بس مش أحسن حاجة، عادي يعني",
    "",
]


class TransformerPredictor:
    """Label and confidence from the saved multilingual classifier."""

    def __init__(self, folder: Path) -> None:
        self.config = json.loads((folder / "labels.json").read_text(encoding="utf-8"))
        self.tokenizer = AutoTokenizer.from_pretrained(str(folder))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(folder))
        self.model.eval()
        torch.set_num_threads(1)

    def predict(self, text: str) -> tuple[str, float]:
        prepared = text if self.config["input"] == "raw" else clean_text(text)
        if not prepared.strip():
            return "neutral", 0.0
        encoded = self.tokenizer([prepared], truncation=True, max_length=self.config["max_length"],
                                 return_tensors="pt")
        with torch.no_grad():
            probabilities = torch.softmax(self.model(**encoded).logits, dim=-1)[0]
        index = int(probabilities.argmax())
        return self.config["labels"][index], float(probabilities[index])


class BaselinePredictor:
    """Label and confidence from the saved TF-IDF pipeline."""

    def __init__(self, name: str) -> None:
        self.pipeline = joblib.load(MODELS / f"baseline_{name}.joblib")

    def predict(self, text: str) -> tuple[str, float]:
        prepared = clean_text(text)
        if not prepared.strip():
            return "neutral", 0.0
        probabilities = self.pipeline.predict_proba([prepared])[0]
        index = int(probabilities.argmax())
        return str(self.pipeline.classes_[index]), float(probabilities[index])


def report(predictor, texts: list[str]) -> None:
    for text in texts:
        label, confidence = predictor.predict(text)
        warning = "  LOW CONFIDENCE" if confidence < LOW_CONFIDENCE else ""
        shown = text if text.strip() else "(empty review)"
        print(f"{label:>9}  {confidence:5.3f}  {shown}{warning}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["transformer", "baseline"], default="transformer")
    parser.add_argument("--run", default="distilmbert-final")
    parser.add_argument("--text", action="append", default=None)
    args = parser.parse_args()

    predictor = (TransformerPredictor(MODELS / args.run) if args.model == "transformer"
                 else BaselinePredictor("tfidf_word"))
    report(predictor, args.text if args.text else DEMO_REVIEWS)


if __name__ == "__main__":
    main()
