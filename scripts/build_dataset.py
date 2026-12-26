"""Assemble the bilingual ReviewPulse dataset: 800 Arabic and 800 English reviews.

Arabic: LABR (Goodreads book reviews). 1-2 stars negative, 3 neutral, 4-5 positive.
English: Amazon Reviews Multi, English split. 0-1 negative, 2 neutral, 3-4 positive.
The same three-way rule is applied to both languages. The English rows are fetched by
scripts/fetch_english.py and cached in data/raw/amazon_en_rows.json.
"""
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data", "processed")
SEED = 42
PER_LANGUAGE = 800
PER_CLASS = {"negative": 267, "neutral": 266, "positive": 267}
ARABIC_MAP = {1: "negative", 2: "negative", 3: "neutral", 4: "positive", 5: "positive"}
ENGLISH_MAP = {0: "negative", 1: "negative", 2: "neutral", 3: "positive", 4: "positive"}


def arabic_rows():
    df = pd.read_csv(os.path.join(RAW, "labr-reviews.tsv"), sep="\t",
                     names=["rating", "review_id", "user_id", "book_id", "text"],
                     dtype={"rating": int}, on_bad_lines="skip")
    df["text"] = df["text"].astype(str).str.strip()
    df = df[(df["text"].str.len() > 0) & (df["rating"].isin(ARABIC_MAP))]
    df["label"] = df["rating"].map(ARABIC_MAP)
    out = []
    for label, want in PER_CLASS.items():
        part = df[df["label"] == label].sample(n=want, random_state=SEED)
        out.append(pd.DataFrame({"text": part["text"].values, "label": label,
                                 "language": "ar", "source": "LABR (Goodreads book reviews)"}))
    return pd.concat(out, ignore_index=True)


def english_rows():
    rows = json.load(open(os.path.join(RAW, "amazon_en_rows.json"), encoding="utf-8"))
    df = pd.DataFrame([{"text": str(r["text"]).strip(), "label": ENGLISH_MAP[r["label"]]}
                       for r in rows if str(r["text"]).strip()])
    out = []
    for label, want in PER_CLASS.items():
        part = df[df["label"] == label].sample(n=want, random_state=SEED)
        out.append(pd.DataFrame({"text": part["text"].values, "label": label,
                                 "language": "en", "source": "Amazon Reviews Multi (English)"}))
    return pd.concat(out, ignore_index=True)


def split(df):
    """70/15/15 split, taken inside each (language, label) group so every split is balanced."""
    train_parts, val_parts, test_parts = [], [], []
    for _, group in df.groupby(["language", "label"], sort=True):
        group = group.sample(frac=1.0, random_state=SEED)
        n = len(group)
        n_train = int(round(0.70 * n))
        n_val = int(round(0.15 * n))
        train_parts.append(group.iloc[:n_train])
        val_parts.append(group.iloc[n_train:n_train + n_val])
        test_parts.append(group.iloc[n_train + n_val:])
    return {"train": pd.concat(train_parts), "val": pd.concat(val_parts),
            "test": pd.concat(test_parts)}


def main():
    os.makedirs(OUT, exist_ok=True)
    data = pd.concat([arabic_rows(), english_rows()], ignore_index=True)
    data = data.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    parts = split(data)
    counts = {"total": len(data)}
    for name, part in parts.items():
        part.to_csv(os.path.join(OUT, f"{name}.csv"), index=False)
        counts[name] = {"rows": len(part),
                        **{f"{k[0]}_{k[1]}": int(v) for k, v in
                           part.groupby(["language", "label"]).size().items()}}
    counts["by_language"] = {k: int(v) for k, v in data["language"].value_counts().items()}
    counts["by_label"] = {k: int(v) for k, v in data["label"].value_counts().items()}
    json.dump(counts, open(os.path.join(OUT, "counts.json"), "w"), indent=1)
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
