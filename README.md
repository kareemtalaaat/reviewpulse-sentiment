# ReviewPulse

## The comparison the model is chosen from

<!-- cv:begin -->
| Model | Accuracy (mean ± sd) | Macro F1 (mean ± sd) |
| --- | --- | --- |
| tfidf_logistic_arabic_norm | 0.5143 ± 0.0219 | 0.5148 ± 0.0217 |
| tfidf_logistic_raw | 0.5062 ± 0.0229 | 0.5071 ± 0.0224 |
| tfidf_logistic_clean | 0.5054 ± 0.0230 | 0.5061 ± 0.0227 |
| tfidf_logistic_char_ngrams | 0.4946 ± 0.0361 | 0.4950 ± 0.0357 |
| dummy_stratified | 0.3196 ± 0.0054 | 0.3188 ± 0.0052 |
| dummy_most_frequent | 0.3330 ± 0.0022 | 0.1666 ± 0.0008 |

Five stratified folds on the 1,120 training rows, seed 42, accuracy and macro F1 both reported. The model is chosen from this table alone: **tfidf_logistic_arabic_norm** at macro F1 0.5148. The test set is not used for the choice.
<!-- cv:end -->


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

## The transformer, run, and what it showed

The brief asks for a multilingual transformer fine-tune next to the baseline. It has been run on a
Colab T4 GPU: `distilbert-base-multilingual-cased`, three epochs, learning rate 2e-5, batch 16, max
length 96, seed 42, on the same 1,120 / 240 / 240 splits. The notebook is
`notebooks/ReviewPulse_Colab_FineTune.ipynb` and the numbers are in
`reports/metrics_transformer.json`.

| Model, same 240 test rows | Macro F1 | Accuracy | Arabic | English |
| --- | --- | --- | --- | --- |
| TF-IDF baseline, same run | **0.5136** | 0.5125 | 0.4656 | 0.5609 |
| Multilingual fine-tune | 0.4959 | 0.4958 | 0.4270 | 0.5504 |

On validation the order reverses: 0.5238 for the fine-tune against 0.4969 for the baseline.

**The fine-tune wins on validation by 0.0269 and loses on test by 0.0177, and both differences sit
inside the noise a 240-row test set can resolve.** The standard error of an accuracy estimate at
0.50 on 240 rows is 0.032, so the test gap is about half of one standard error. The honest reading
is that the two models are level on this data. `TRANSFORMER.md` sets out the full argument, the
per-epoch curve, the error categories and why the test set was not opened a second time.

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
- `notebooks/ReviewPulse_Colab_FineTune.ipynb` - the multilingual fine-tune that was run, with its Trainer block
- `reports/` - metrics, ablation, error tags and the error analysis, plus the transformer's own
  `metrics_transformer.json`, `test_predictions_transformer.csv` and
  `errors_to_review_transformer.csv`
