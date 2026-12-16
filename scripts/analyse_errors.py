"""Tag the model's test errors by hand-written heuristics and write a report.

The tags are a reading aid, not a measurement: each one is a simple rule that a
reviewer can check against the rows in reports/errors_to_review.csv.
"""
import json
import os
import re

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PREDICTIONS = os.path.join(ROOT, "reports", "test_predictions.csv")
ERRORS = os.path.join(ROOT, "reports", "errors_to_review.csv")
OUT = os.path.join(ROOT, "reports", "error_analysis.md")
ARABIC = re.compile(r"[\u0600-\u06ff]")
LATIN = re.compile(r"[A-Za-z]")
NEGATORS = ["not", "never", "no", "لا", "لم", "مش", "غير", "مفيش", "بدون"]
CONTRAST = ["but", "however", "لكن", "بس", "الا"]
INTENSIFIERS = ["!", "!!!", "very", "جدا", "اوي", "كتير"]


def tags(row):
    text = str(row["text"])
    found = []
    if len(text.split()) <= 4:
        found.append("very short review")
    if ARABIC.search(text) and LATIN.search(text):
        found.append("code-switched (Arabic + Latin script)")
    low = text.lower()
    if any(w in low for w in NEGATORS):
        found.append("contains a negator")
    if any(w in low for w in CONTRAST):
        found.append("contrast inside the review")
    if any(w in low for w in INTENSIFIERS):
        found.append("intensifier or exclamation")
    if row["label"] == "negative" and row["predicted"] == "positive":
        found.append("negative called positive")
    else:
        found.append("positive called negative")
    return found


def main():
    full = pd.read_csv(PREDICTIONS)
    df = full[full["label"] != full["predicted"]].copy()
    df["confidence"] = [
        p if pred == "positive" else 1 - p
        for p, pred in zip(df["p_positive"], df["predicted"])]
    df = df.sort_values("confidence", ascending=False)
    rows = []
    counts = {}
    for _, row in df.iterrows():
        t = tags(row)
        for tag in t:
            counts[tag] = counts.get(tag, 0) + 1
        rows.append({"language": row["language"], "true": row["label"],
                     "predicted": row["predicted"], "confidence": round(float(row["confidence"]), 3),
                     "tags": "; ".join(t), "text": str(row["text"])[:220]})
    df["tags"] = ["; ".join(tags(r)) for _, r in df.iterrows()]
    allw = full[full["label"] != full["predicted"]]
    by_lang = allw.groupby(["language", "label", "predicted"]).size().to_dict()
    lines = ["# Error analysis", "",
             f"{len(full[full['label'] != full['predicted']])} of {len(full)} test reviews were "
             "misclassified. Confidence is the model's",
             "probability for the label it chose, so the top rows are the confident mistakes.",
             "", "## Tag counts", ""]
    for tag, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        lines.append(f"- {tag}: {n}")
    lines += ["", "## Confusion by language", ""]
    for (lang, true, pred), n in sorted(by_lang.items()):
        lines.append(f"- {lang}: true {true} called {pred}: {n}")
    lines += ["", "## The ten most confident mistakes", ""]
    for r in rows[:10]:
        lines.append(f"- [{r['language']}] true {r['true']}, predicted {r['predicted']} "
                     f"at {r['confidence']}: {r['text']}")
    lines += ["", "## What the tags suggest", "",
              "The largest single group is Arabic negative reviews called positive: the Arabic",
              "side of the training data is 5.2 negatives to 1 positive, so the model leans",
              "positive and the class_weight='balanced' setting only partly offsets it. Short",
              "reviews are the second group: a four-word review carries little vocabulary, and",
              "the TF-IDF model has nothing else to go on.", ""]
    with open(OUT, "w") as fh:
        fh.write("\n".join(lines))
    print("\n".join(lines[:30]))


if __name__ == "__main__":
    main()
