"""Fine-tune a multilingual transformer on the training split.

Model: distilbert-base-multilingual-cased (Apache-2.0), the smallest standard
multilingual encoder that covers Arabic and English with one tokenizer.
The lower four of the six encoder layers and the embedding matrix are frozen
and the top two layers plus the classification head are trained.  That is a
compute decision, not a modelling one: it fits the fine-tune in about 2 GB of
RAM on a CPU, and the model card records it as a limitation.

The validation split is evaluated every 20 optimisation steps and the
checkpoint with the best validation macro F1 is kept and reloaded at the end.
The test split is never read here.

The script saves a checkpoint every 20 steps and can be restarted with
--resume, so a slow single-core machine can finish the run in several sittings
without losing progress.  Restarting is part of the documented workflow.

Outputs
-------
models/<run-name>/                    model, tokenizer, label mapping
outputs/transformer_<run-name>.json   validation metrics per evaluation, runtime
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments)

from preprocessing import clean_text

ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
MODELS = ROOT / "models"
LABELS = ["negative", "neutral", "positive"]
SEED = 42
MODEL_NAME = "distilbert-base-multilingual-cased"
MAX_LENGTH = 96


def load_split(name: str, text_column: str, tokenizer):
    """Tokenise one split.  `text_column` is raw or cleaned text, chosen by the
    caller, so the same code runs both arms of the input ablation."""
    from datasets import Dataset

    df = pd.read_csv(PROCESSED / "reviews.csv")
    df = df[df["split"] == name].reset_index(drop=True)
    df["model_text"] = df["text"] if text_column == "raw" else df["text"].map(clean_text)
    df["labels"] = df["label"].map({label: i for i, label in enumerate(LABELS)})
    ds = Dataset.from_pandas(df[["model_text", "labels", "id"]], preserve_index=False)
    return ds.map(lambda batch: tokenizer(batch["model_text"], truncation=True,
                                          max_length=MAX_LENGTH), batched=True)


def metrics_for(eval_pred) -> dict:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"accuracy": accuracy_score(labels, preds),
            "macro_f1": f1_score(labels, preds, average="macro")}


def freeze_lower_layers(model) -> int:
    """Freeze embeddings and the first four of six encoder layers."""
    for param in model.distilbert.embeddings.parameters():
        param.requires_grad = False
    for index, layer in enumerate(model.distilbert.transformer.layer):
        if index < 4:
            for param in layer.parameters():
                param.requires_grad = False
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def latest_checkpoint(ckpt_dir: Path) -> str | None:
    """Newest checkpoint that finished writing.

    An interrupted run can leave a half-written checkpoint folder behind, so a
    folder only counts when its trainer state and its weights are both there.
    """
    paths = glob.glob(str(ckpt_dir / "checkpoint-*"))
    complete = [p for p in paths
                if (Path(p) / "trainer_state.json").exists()
                and any((Path(p) / name).exists()
                        for name in ["model.safetensors", "pytorch_model.bin"])]
    if not complete:
        return None
    return max(complete, key=lambda p: int(re.search(r"checkpoint-(\d+)$", p).group(1)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", choices=["raw", "cleaned"], default="cleaned")
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--resume", action="store_true",
                        help="continue from the newest checkpoint in the run folder")
    args = parser.parse_args()

    run_name = args.run_name or f"distilmbert-{args.input}"
    out_dir = MODELS / run_name
    ckpt_dir = MODELS / f"checkpoints-{run_name}"
    OUTPUTS.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    started = time.time()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)),
        label2id={label: i for i, label in enumerate(LABELS)})
    trainable = freeze_lower_layers(model)

    train_ds = load_split("train", args.input, tokenizer)
    val_ds = load_split("val", args.input, tokenizer)

    training_args = TrainingArguments(
        output_dir=str(ckpt_dir),
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=32,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        eval_strategy="steps",
        eval_steps=20,
        save_strategy="steps",
        save_steps=20,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_steps=20,
        seed=SEED,
        data_seed=SEED,
        report_to=[],
        use_cpu=True,
        dataloader_num_workers=0,
    )

    trainer = Trainer(model=model, args=training_args, train_dataset=train_ds,
                      eval_dataset=val_ds, processing_class=tokenizer,
                      data_collator=DataCollatorWithPadding(tokenizer),
                      compute_metrics=metrics_for)

    resume_from = latest_checkpoint(ckpt_dir) if args.resume else None
    print(f"resume_from={resume_from}", flush=True)
    trainer.train(resume_from_checkpoint=resume_from)

    val_metrics = trainer.evaluate()
    runtime = round(time.time() - started, 1)

    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    (out_dir / "labels.json").write_text(json.dumps({
        "labels": LABELS,
        "base_model": MODEL_NAME,
        "trainable_parameters": trainable,
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "input": args.input,
        "max_length": MAX_LENGTH,
        "seed": SEED,
    }, indent=2), encoding="utf-8")

    history = [entry for entry in trainer.state.log_history if "eval_macro_f1" in entry]
    result = {
        "run_name": run_name,
        "input": args.input,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "train_rows": len(train_ds),
        "val_rows": len(val_ds),
        "trainable_parameters": trainable,
        "runtime_seconds_this_invocation": runtime,
        "val_accuracy": round(float(val_metrics["eval_accuracy"]), 4),
        "val_macro_f1": round(float(val_metrics["eval_macro_f1"]), 4),
        "eval_history": [{"step": h.get("step"),
                          "val_accuracy": round(h["eval_accuracy"], 4),
                          "val_macro_f1": round(h["eval_macro_f1"], 4)} for h in history],
    }
    (OUTPUTS / f"transformer_{run_name}.json").write_text(json.dumps(result, indent=2),
                                                          encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "eval_history"}, indent=2))


if __name__ == "__main__":
    main()
