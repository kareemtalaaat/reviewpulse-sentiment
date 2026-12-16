"""Assemble the bilingual ReviewPulse dataset from public sources.

Arabic: LABR (Large-scale Arabic Book Reviews), ratings 1-5 from Goodreads.
    1-2 -> negative, 4-5 -> positive, 3 dropped (neutral, no clear side).
English: UCI "Sentiment Labelled Sentences" (Amazon, IMDb, Yelp), 0 -> negative, 1 -> positive.

Split: 70/15/15 stratified by (language, label) with seed 42, so both languages
and both classes appear in every split. Written to data/processed/.
"""
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data", "processed")
SEED = 42


def load_arabic():
    df = pd.read_csv(os.path.join(RAW, "labr-reviews.tsv"), sep="\t",
                     names=["rating", "review_id", "user_id", "book_id", "text"],
                     dtype={"rating": int}, on_bad_lines="skip")
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() > 0]
    mapping = {1: "negative", 2: "negative", 4: "positive", 5: "positive"}
    dropped = int((df["rating"] == 3).sum())
    df = df[df["rating"].isin(mapping)]
    out = pd.DataFrame({
        "text": df["text"].values,
        "label": [mapping[r] for r in df["rating"]],
        "language": "ar",
        "source": "LABR (Goodreads book reviews)",
    })
    return out, dropped


def load_english():
    frames = []
    for fname, name in (("amazon_cells_labelled.txt", "Amazon reviews"),
                        ("imdb_labelled.txt", "IMDb reviews"),
                        ("yelp_labelled.txt", "Yelp reviews")):
        path = os.path.join(RAW, "sentiment labelled sentences", fname)
        rows = []
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.rstrip("\n")
                if not line.strip() or "\t" not in line:
                    continue
                text, label = line.rsplit("\t", 1)
                rows.append((text.strip(), "positive" if label.strip() == "1" else "negative"))
        frames.append(pd.DataFrame(rows, columns=["text", "label"]).assign(
            language="en", source=name))
    return pd.concat(frames, ignore_index=True), 0


def split(df):
    parts = {}
    for name, frac in (("train", 0.70), ("val", 0.15)):
        picked = []
        for _, group in df.groupby(["language", "label"], sort=True):
            picked.append(group.sample(frac=frac, random_state=SEED))
        parts[name] = pd.concat(picked)
        df = df.drop(parts[name].index)
    parts["test"] = df
    return parts


def main():
    os.makedirs(OUT, exist_ok=True)
    ar, dropped_neutral = load_arabic()
    en, _ = load_english()
    data = pd.concat([ar, en], ignore_index=True)
    data = data.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    parts = split(data)
    counts = {"total": len(data), "arabic_neutral_dropped": dropped_neutral}
    for name, part in parts.items():
        part.to_csv(os.path.join(OUT, f"{name}.csv"), index=False)
        counts[name] = {"rows": len(part),
                        **{f"{k[0]}_{k[1]}": int(v) for k, v in
                           part.groupby(["language", "label"]).size().items()}}
    counts["by_language"] = {k: int(v) for k, v in data["language"].value_counts().items()}
    counts["by_label"] = {k: int(v) for k, v in data["label"].value_counts().items()}
    with open(os.path.join(OUT, "counts.json"), "w") as fh:
        json.dump(counts, fh, indent=1)
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
