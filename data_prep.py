"""Build the bilingual ReviewPulse dataset and the train/validation/test splits.

Two public, licensed review datasets are used:

* Arabic  - LABR (book reviews from Goodreads, 1-5 stars).
* English - Yelp review full (local-business reviews, 1-5 stars).

The script maps both star scales with the same rule, adds a language column,
removes duplicate and empty reviews, samples a fixed number of rows per
language and class with a fixed seed, then writes a stratified split.  It runs
before any model exists, so nothing about the modelling can influence it.

Outputs
-------
data/processed/reviews.csv        full text, local only, never committed
data/splits/{train,val,test}.csv  ids + language + label + source, committed
outputs/split_summary.csv         counts per split, language and label
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from preprocessing import is_usable, redact_pii

SEED = 42
PER_CLASS_PER_LANGUAGE = 400      # 400 x 3 classes = 1200 rows per language
LABELS = ["negative", "neutral", "positive"]
STAR_TO_LABEL = {1: "negative", 2: "negative", 3: "neutral", 4: "positive", 5: "positive"}

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
SPLITS = ROOT / "data" / "splits"
PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"


def review_id(language: str, text: str) -> str:
    """Stable, unique id: sha1 of the raw text, so the same review always has
    the same id and two different reviews can never share one."""
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
    return f"{language}-{digest}"


def load_arabic() -> pd.DataFrame:
    """LABR: ClassLabel 1..5 becomes 0..4, then the shared star rule applies."""
    from datasets import load_dataset

    ds = load_dataset("mohamedadaly/labr", split="train")
    df = pd.DataFrame({"text": ds["text"], "stars": [int(x) + 1 for x in ds["label"]]})
    df["language"] = "ar"
    df["source"] = "LABR (mohamedadaly/labr, train split)"
    return df


def load_english(stream_rows: int = 3000) -> pd.DataFrame:
    """Yelp review full: 1..5 stars.  A seeded streaming shuffle draws a sample
    so the whole 650k-row split is never downloaded; the sample is cached so
    every later run uses exactly the same rows."""
    from datasets import load_dataset

    cache = RAW / "yelp_sample.parquet"
    if cache.exists():
        df = pd.read_parquet(cache)
    else:
        stream = load_dataset("Yelp/yelp_review_full", split="train", streaming=True)
        stream = stream.shuffle(seed=SEED, buffer_size=2000)
        rows = list(stream.take(stream_rows))
        df = pd.DataFrame({"text": [r["text"] for r in rows],
                           "stars": [int(r["label"]) + 1 for r in rows]})
        RAW.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache, index=False)
    df["language"] = "en"
    df["source"] = "Yelp review full (Yelp/yelp_review_full, train split, seeded sample)"
    return df


def clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the label rule, drop unusable rows, drop duplicates, redact PII."""
    df = df.copy()
    df["label"] = df["stars"].map(STAR_TO_LABEL)
    df = df.dropna(subset=["label"])
    df["text"] = df["text"].astype(str).map(lambda t: redact_pii(" ".join(t.split())))
    before = len(df)
    df = df[df["text"].map(is_usable)]
    df["id"] = [review_id(lang, text) for lang, text in zip(df["language"], df["text"])]
    df = df.drop_duplicates(subset=["id"]).drop_duplicates(subset=["text"])
    print(f"  {before} rows -> {len(df)} after removing empty and duplicate reviews")
    return df[["id", "text", "language", "label", "source"]]


def sample_balanced(df: pd.DataFrame, per_class: int, seed: int) -> pd.DataFrame:
    """Take the same number of rows per (language, label), sorted by id first
    so the sample does not depend on the order the source returned rows in."""
    parts = []
    for language in sorted(df["language"].unique()):
        for label in LABELS:
            pool = df[(df["language"] == language) & (df["label"] == label)].sort_values("id")
            take = min(per_class, len(pool))
            if take < per_class:
                print(f"  WARNING: only {take} {language}/{label} rows available")
            parts.append(pool.sample(n=take, random_state=seed))
    return pd.concat(parts).sort_values("id").reset_index(drop=True)


def split_frame(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """70/15/15 stratified by (language, label) so every split holds every
    language and class.  The split is created here, before any model exists."""
    strat = df["language"] + "_" + df["label"]
    train, rest = train_test_split(df, test_size=0.30, random_state=seed, stratify=strat)
    val, test = train_test_split(rest, test_size=0.50, random_state=seed,
                                 stratify=rest["language"] + "_" + rest["label"])
    train = train.assign(split="train")
    val = val.assign(split="val")
    test = test.assign(split="test")
    return pd.concat([train, val, test]).sort_values("id").reset_index(drop=True)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for split in ["train", "val", "test"]:
        part = df[df["split"] == split]
        for language in ["ar", "en"]:
            for label in LABELS:
                n = int(((part["language"] == language) & (part["label"] == label)).sum())
                rows.append({"split": split, "language": language, "label": label, "rows": n})
        rows.append({"split": split, "language": "all", "label": "all", "rows": len(part)})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-class", type=int, default=PER_CLASS_PER_LANGUAGE)
    args = parser.parse_args()

    for path in (RAW, SPLITS, PROCESSED, OUTPUTS):
        path.mkdir(parents=True, exist_ok=True)

    print("Loading LABR (Arabic)...")
    arabic = clean_frame(load_arabic())
    print("Loading Yelp review full (English, seeded sample)...")
    english = clean_frame(load_english())

    combined = pd.concat([arabic, english], ignore_index=True)
    sampled = sample_balanced(combined, args.per_class, SEED)
    split = split_frame(sampled, SEED)

    split.to_csv(PROCESSED / "reviews.csv", index=False, encoding="utf-8")
    for name in ["train", "val", "test"]:
        part = split[split["split"] == name]
        # Only the split definition is committed: id, language, label, source.
        # The review text stays out of the repository because neither licence
        # allows redistribution.
        part[["id", "language", "label", "source"]].to_csv(
            SPLITS / f"{name}.csv", index=False, encoding="utf-8")
    summary = summarise(split)
    summary.to_csv(OUTPUTS / "split_summary.csv", index=False, encoding="utf-8")

    counts = {
        "seed": SEED,
        "rows_total": int(len(split)),
        "rows_ar": int((split["language"] == "ar").sum()),
        "rows_en": int((split["language"] == "en").sum()),
        "split_sizes": {k: int((split["split"] == k).sum()) for k in ["train", "val", "test"]},
        "test_rows_ar": int(((split["split"] == "test") & (split["language"] == "ar")).sum()),
        "test_rows_en": int(((split["split"] == "test") & (split["language"] == "en")).sum()),
        "duplicate_ids": int(split["id"].duplicated().sum()),
        "label_counts": split["label"].value_counts().to_dict(),
        "language_counts": split["language"].value_counts().to_dict(),
    }
    (OUTPUTS / "dataset_summary.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    print(json.dumps(counts, indent=2))
    print(summary[summary["label"] == "all"].to_string(index=False))


if __name__ == "__main__":
    main()
