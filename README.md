# ReviewPulse

Three-class sentiment for Arabic and English customer reviews: negative, neutral, positive.
800 reviews per language, a documented preprocessing pipeline, a TF-IDF baseline measured
against a dummy baseline, per-language and per-class metrics with a bootstrap interval, an
error analysis and a model card.

## The dataset, and the label rule

1,600 reviews, 800 Arabic and 800 English, balanced across the three classes.

| Language | Source | Rule |
| --- | --- | --- |
| Arabic | LABR (Goodreads book reviews, 2013) | 1-2 stars negative, 3 neutral, 4-5 positive |
| English | Amazon Reviews Multi, English split | 0-1 stars negative, 2 neutral, 3-4 positive |

The same three-way rule is applied to both languages, and the neutral class is real: a
three-star review is kept as neutral rather than folded into a side. Split 70/15/15 inside
every (language, label) group with seed 42: 1,120 train, 240 validation, 240 test. The test
set was scored once.

Licences, and what each one actually permits, are in `LICENSES.md`.

## Results

| Metric | Value |
| --- | --- |
| CV macro F1 on training data (5 folds) | 0.4950 +/- 0.0357 |
| Test macro F1 | **0.5558**, 95% CI [0.4901, 0.6158] |
| Test accuracy | 0.5583 |
| Dummy baseline (stratified), test macro F1 | 0.2995 |
| Difference against the dummy | **+0.2563**, 95% CI [0.1679, 0.3424] |
| Arabic test (120 rows) | macro F1 0.5286 |
| English test (120 rows) | macro F1 0.5837 |

Per class on test: negative precision 0.604, recall 0.688, F1 0.643; neutral 0.447 / 0.425 /
0.436; positive 0.616 / 0.562 / 0.588.

The neutral class is the weak one, as the brief predicts it will be. In the confusion matrix
it is mostly confused with whichever side of the review dominates the text.

## Preprocessing ablation, decided on validation

| Variant | Validation macro F1 |
| --- | --- |
| character n-grams (chosen) | 0.5273 |
| word n-grams, Arabic normalisation | 0.5204 |
| word n-grams, cleaning only | 0.5151 |
| raw text | 0.5151 |

Character n-grams win on a three-class task with short English sentences and dialect Arabic,
because they survive misspellings and dialect spelling that word tokens do not share.

## Errors

106 of the 240 test reviews are misclassified, listed in `reports/errors_to_review.csv` with
their language, source and true label, ready to tag. The pattern to look for first is neutral
reviews read as positive: a lukewarm review shares most of its vocabulary with a positive one.

## The transformer, honestly

The brief asks for a multilingual transformer fine-tune next to the baseline. It is **not
run**, and no transformer number appears anywhere in this repository: this machine has one
CPU core and about 1 GB of RAM. `TRANSFORMER.md` holds the plan, the subset size, the epochs
and what the small scale would and would not support. On a free GPU notebook it is about
fifteen minutes of work.

## Reproduce

```bash
pip install -r requirements.txt
python scripts/build_dataset.py      # 800 + 800 rows, three classes, 70/15/15
python -m src.train                  # ablation, CV, one test pass, bootstrap
python scripts/analyse_errors.py     # error tags and reports/error_analysis.md
python predict.py "It is a book. It arrived."
python -m pytest -q
```

## Files

- `scripts/build_dataset.py`, `scripts/fetch_english.py` - dataset assembly and the English fetch
- `src/preprocess.py` - one function per normalisation step, plus an sklearn wrapper
- `src/train.py` - ablation on validation, CV on train, one test pass, bootstrap intervals
- `predict.py` - command-line scoring, trains and saves the model when none exists
- `REPORT.md`, `MODEL_CARD.md`, `LICENSES.md`, `TRANSFORMER.md`
- `reports/` - metrics, ablation, error tags and the error analysis
