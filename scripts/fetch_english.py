"""Fetch the English reviews from the Hugging Face dataset server and cache them locally.

The English half of the dataset is 1,500 rows sampled evenly across the five star ratings,
300 rows per rating, so the three classes can be built without touching a private source.
The cached file is data/raw/amazon_en_rows.json; the build script reads it.
"""
import json
import os
import urllib.request
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "raw", "amazon_en_rows.json")
BASE = ("https://datasets-server.huggingface.co/rows?dataset=SetFit/"
        "amazon_reviews_multi_en&config=default&split=train")


def fetch(offset, length=100):
    """Return one page of rows from the dataset server."""
    url = f"{BASE}&offset={offset}&length={length}"
    with urllib.request.urlopen(url, timeout=60) as fh:
        return [row["row"] for row in json.load(fh)["rows"]]


def main():
    rows = []
    for start in (0, 40000, 80000, 120000, 160000):
        for offset in (start, start + 100, start + 200):
            rows.extend(fetch(offset))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(rows, open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
    print("rows:", len(rows), Counter(row["label"] for row in rows))


if __name__ == "__main__":
    main()
