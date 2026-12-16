# ReviewPulse

A bilingual (Arabic + English) sentiment classifier for customer reviews: a documented
preprocessing pipeline, a TF-IDF baseline measured against two dummy baselines, per-language
error analysis, and a model card that says what the model is bad at.

The transformer fine-tune the brief asks for was **not run**: this build machine has one CPU
core and about 1 GB of RAM. The plan and the code path are in `TRANSFORMER.md`, and no
transformer numbers appear anywhere in this repository.

## Results

| Metric | Value |
| --- | --- |
| CV macro F1 on training data (5 folds) | 0.8107 +/- 0.0032 |
| Test macro F1 (13,783 rows) | **0.8188**, 95% CI [0.8103, 0.8275] |
| Test accuracy | 0.8868 |
| Dummy, most frequent | macro F1 0.4506 / accuracy 0.8201 |
| Dummy, stratified | macro F1 0.5066 / accuracy 0.7100 |
| Arabic test | macro F1 0.8142 (n = 13,019) |
| English test | macro F1 0.7162 (n = 764) |
| Latency | 0.09 ms per review, single core |

Confusion matrix, rows true, columns predicted, [negative, positive]:
`[[1890, 589], [971, 10333]]`.

## Data

54,056 reviews assembled by `scripts/build_dataset.py` from two public sources:

- **Arabic**: LABR (Goodreads book reviews, 2013), 51,056 rows. Stars 1-2 -> negative,
  4-5 -> positive, **3 dropped** (12,201 reviews): undecided is not a class.
- **English**: UCI Sentiment Labelled Sentences (Amazon, IMDb, Yelp), 3,000 rows, binary.

Split 70/15/15 stratified by (language, label), seed 42: 37,839 train, 2,434 validation,
13,783 test. The test set was scored once. Labels, licence check and known biases are in
`DATASET_CARD.md`, including the honest part: LABR's repository licence is GPL-2.0 but the
review text comes from Goodreads, so its use here is a research-use argument, not a
commercial clearance.

## Preprocessing, and whether each step helps

`src/preprocess.py` holds one function per step, and `src/train.py` measures each variant on
the validation split instead of assuming:

| Variant | Validation macro F1 | Arabic | English |
| --- | --- | --- | --- |
| raw text | 0.8150 | 0.8103 | 0.6969 |
| + cleaning (URLs, punctuation, case) | 0.8137 | 0.8087 | 0.6969 |
| + Arabic normalisation (diacritics, alef/yeh/teh-marbuta) | **0.8233** | 0.8214 | 0.6780 |
| + character n-grams instead of words | 0.8022 | 0.7966 | 0.7109 |

Arabic normalisation earns its place (+0.011 on Arabic). Character n-grams help English
and hurt Arabic, and Arabic is 94% of the data. The obvious next test is a per-language
vectoriser; it is named in the model card rather than quietly skipped.

## Errors

1,560 of 13,783 test reviews are misclassified. `reports/error_analysis.md` tags every one
(negator present 1,192; positive called negative 971; contrast inside the review 852;
negative called positive 589) and lists the most confident mistakes, which are sarcasm and
double negation:

- `خمس نجوم للقبح` ("five stars for the ugliness") -> positive at 0.997, true negative.
- "Not too screamy not to masculine but just right." -> negative at 0.99, true positive.

## Out of domain, and it shows

The two service reviews in the course's sample files are both wrong:

- "Delivery was fast and the box was sealed" -> negative, p_positive 0.307
- "التوصيل اتأخر أسبوع كامل والمندوب مردش على التليفون خالص" -> positive, p_positive 0.816

The model learned book reviews and product one-liners. For delivery-feedback triage it
would need dialect service reviews in the training data first. That is in `MODEL_CARD.md`
too, not only here.

## Reproduce

```bash
pip install -r requirements.txt
mkdir -p data/raw
# LABR (github.com/mohamedadaly/LABR, data/reviews.tsv) -> data/raw/labr-reviews.tsv
# UCI Sentiment Labelled Sentences -> data/raw/sentiment labelled sentences/*.txt
python scripts/build_dataset.py     # writes data/processed/{train,val,test}.csv + counts.json
python -m src.train                 # ablation, CV, one test pass; ~2 min single core
python scripts/analyse_errors.py    # writes reports/error_analysis.md
python predict.py "Delivery was fast and the box was sealed"
python -m pytest -q                 # 7 tests on the preprocessing steps
```

The processed CSVs are not committed (31 MB); the build script regenerates them from the
two public sources.

## Files

- `src/preprocess.py` - one function per normalisation step, plus an sklearn-compatible wrapper
- `src/train.py` - ablation on validation, CV on train, one test pass, bootstrap CI, artefacts
- `src/config.py`, `config.toml` - every value and path in one place
- `scripts/build_dataset.py` - dataset assembly and label mapping
- `scripts/analyse_errors.py` - error tagging and `reports/error_analysis.md`
- `predict.py` - command-line scoring, trains and saves the model if none exists
- `DATASET_CARD.md`, `MODEL_CARD.md`, `TRANSFORMER.md`
- `reports/` - metrics.json, ablation.csv, cv.json, errors_to_review.csv, error_analysis.md
