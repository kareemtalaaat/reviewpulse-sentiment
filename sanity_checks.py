"""Sanity checks that have to pass before a fine-tune is believed.

Four checks, each one the brief asks for:

1. tokenized batch shapes and dtypes - the tensors the model actually receives;
2. an overfit-one-batch run - sixteen reviews, thirty steps, the loss must fall
   a long way, which proves the training loop can learn at all;
3. the tokenizer and the model come from the same checkpoint;
4. the label names saved with the model match the mapping used everywhere else.

Output: outputs/sanity_checks.log (and the same lines on stdout).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from preprocessing import clean_text

ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
MODELS = ROOT / "models"
LABELS = ["negative", "neutral", "positive"]
MODEL_NAME = "distilbert-base-multilingual-cased"
RUN = "distilmbert-final"


def main() -> None:
    lines: list[str] = []

    def say(message: str) -> None:
        print(message)
        lines.append(message)

    reviews = pd.read_csv(PROCESSED / "reviews.csv")
    train = reviews[reviews["split"] == "train"].head(16).reset_index(drop=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    encoded = tokenizer(train["text"].map(clean_text).tolist(), truncation=True,
                        max_length=96, padding=True, return_tensors="pt")
    say("CHECK 1 tokenized batch")
    for key, value in encoded.items():
        say(f"  {key}: shape={tuple(value.shape)} dtype={value.dtype}")
    say(f"  label mapping used by the project: {LABELS}")

    torch.set_num_threads(1)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=3, id2label=dict(enumerate(LABELS)),
        label2id={label: i for i, label in enumerate(LABELS)})
    for param in model.distilbert.embeddings.parameters():
        param.requires_grad = False
    for index, layer in enumerate(model.distilbert.transformer.layer):
        if index < 4:
            for param in layer.parameters():
                param.requires_grad = False

    labels = torch.tensor([LABELS.index(label) for label in train["label"]])
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-5)
    model.train()
    losses = []
    for _ in range(30):
        output = model(**encoded, labels=labels)
        output.loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        losses.append(float(output.loss))
    say("CHECK 2 overfit one batch (16 reviews, 30 steps)")
    say(f"  loss first={losses[0]:.4f} last={losses[-1]:.4f} min={min(losses):.4f}")
    assert losses[-1] < losses[0] * 0.5, "the training loop did not learn on one batch"
    say("  PASS: the loss fell by more than half")

    saved = MODELS / RUN
    saved_config = json.loads((saved / "labels.json").read_text(encoding="utf-8"))
    saved_model = AutoModelForSequenceClassification.from_pretrained(str(saved))
    saved_tokenizer = AutoTokenizer.from_pretrained(str(saved))
    say("CHECK 3 tokenizer and model come from the same checkpoint")
    say(f"  labels.json base model: {saved_config['base_model']}")
    say(f"  model vocab size: {saved_model.config.vocab_size}, "
        f"tokenizer vocab size: {saved_tokenizer.vocab_size}")
    assert saved_config["base_model"] == MODEL_NAME
    assert saved_model.config.vocab_size == saved_tokenizer.vocab_size

    say("CHECK 4 label names in the saved model match the project mapping")
    say(f"  saved id2label: {saved_model.config.id2label}")
    assert [saved_model.config.id2label[i] for i in range(3)] == LABELS
    say("  PASS")

    (OUTPUTS / "sanity_checks.log").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
