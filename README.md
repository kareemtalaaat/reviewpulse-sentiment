# ReviewPulse Bilingual Sentiment Analyzer

Sentiment classification of Arabic and English customer reviews into negative,
neutral and positive, comparing a cheap TF-IDF baseline with a fine-tuned
multilingual transformer and reporting the comparison honestly.

Course 4 independent project, AMIT Learning (AI-Powered Data Science & Machine
Learning). Every number in `REPORT.md` is produced by a script in this
repository; the file each one comes from is named next to it.

## What is here

```
data_prep.py            builds the bilingual dataset and the stratified splits
preprocessing.py        the one cleaning function used everywhere, plus redaction
train_baselines.py      dummy, word TF-IDF and character TF-IDF pipelines, 5-fold CV
train_transformer.py    fine-tunes distilbert-base-multilingual-cased
evaluate.py             per-class / per-language metrics, confusion matrices, bootstrap
error_analysis.py       exports the misclassified validation reviews for hand tagging
report_error_types.py   counts the hand-written error types
improve.py              tests the negation-marking fix on the validation split
predict.py              label + confidence for a new review
measure_latency.py      per-review latency and model size
sanity_checks.py        tokenised shapes, overfit-one-batch, tokenizer/checkpoint, labels
check_splits.py         split overlap, coverage, seed reproducibility, size rules
pii_scan.py             scans every committed file for e-mail addresses and phone numbers
tests/test_preprocessing.py   7 assert-based tests for the cleaning function
outputs/                every result quoted in the report
error_analysis.csv      136 tagged validation errors, utf-8-sig
```

## Data

| Source | Language | Domain | Licence |
| --- | --- | --- | --- |
| `mohamedadaly/labr` on the Hugging Face Hub (LABR, 1-5 stars) | Arabic | books (Goodreads) | research use, see `LICENSES.md` |
| `Yelp/yelp_review_full` on the Hugging Face Hub (1-5 stars) | English | local businesses | Yelp Open Dataset licence, see `LICENSES.md` |

Label mapping, the same rule for both sources: 1-2 stars negative, 3 stars
neutral, 4-5 stars positive. The rule keeps the two datasets comparable, and it
is the reason the neutral class is the hardest: a 3-star review is often mixed
rather than neutral, and nothing in the text marks the boundary.

Duplicates are removed by text and by a sha1 id before sampling, so the same
review can never appear twice with two ids. 1,200 rows per language are sampled
(400 per class), giving 2,400 rows: 1,680 train, 360 validation, 360 test,
stratified by (language, label) with seed 42. The test split holds 180 Arabic
and 180 English reviews.

Neither licence allows redistribution, so the repository commits the split
definition (`data/splits/*.csv`: id, language, label, source) and not the text.
`data_prep.py` rebuilds the dataset from the Hub and recreates the same ids.

## Preprocessing decisions, one reason each

| Step | Why |
| --- | --- |
| HTML removed | markup is not language and carries no sentiment |
| URLs replaced by `urltoken` | a link is a signal; its spelling is noise |
| lowercased | "Good" and "good" are the same word |
| Arabic diacritics, tatweel removed | decoration that changes the token, not the meaning |
| alef/yaa/taa-marbuta normalised | five spellings of one word become one token |
| repeated letters capped at two | "sooooo" keeps its emphasis, stops becoming a new token |
| punctuation removed | "!!!" is intensity a bag-of-words model cannot weight |
| **numbers kept** | "1000 EGP" and "2 days" are evidence |
| **negation words kept** | a stop-word list with "not" turns "not good" into "good" |

Tests: `python tests/test_preprocessing.py` (7 asserts, including the number
1000 surviving and a negation surviving).

## Why character n-grams help Arabic

Arabic spelling is not stable in user text: the same word is written with or
without diacritics, with tatweel stretched for emphasis, with أ/ا/إ for the same
alef, and with ة or ه at the end. Word tokens then split one word across several
vocabularies, and a word the training data never saw is invisible at prediction
time. Character n-grams (3-5, inside word boundaries) match on the parts that
survive the variation, so a review that spells a word differently still shares
most of its character n-grams with the training examples. That is the mechanism;
the measurement below shows it did not translate into a clear win on this data.

## Results

Validation (used for every decision) and test (scored once), macro F1:

| Model | Val macro F1 | Test macro F1 | Test Arabic | Test English |
| --- | --- | --- | --- | --- |
| Dummy (most frequent) | 0.1667 | 0.1667 | 0.1667 | 0.1667 |
| TF-IDF word 1-2 gram + logistic regression | **0.6205** | 0.6115 | 0.5287 | 0.6939 |
| TF-IDF char 3-5 gram + logistic regression | 0.6041 | **0.6175** | 0.5838 | 0.6488 |
| distilbert-base-multilingual-cased | 0.4719 | 0.4259 | 0.3937 | 0.4488 |

5-fold cross-validation on the training split (the selection evidence):
word 0.5663 +/- 0.0328, character 0.5667 +/- 0.0352, dummy 0.1667. The two
TF-IDF variants are 0.0004 apart, far inside one standard deviation, so the
selection rule - highest mean wins, and inside one standard deviation the
cheaper model wins - picks the word model and the report says the evidence
cannot separate them. On the test set the character model is 0.006 ahead, which
is the same non-result seen from the other side.

Cleaned versus raw input for the transformer, measured on validation with the
same budget for both arms: raw 0.4719, cleaned 0.4605. Raw text was chosen
because it measured better, not because it was expected to.

Bootstrap (1,000 paired resamples, same rows for both models): the transformer
minus the selected baseline is -0.1856 on test (95% CI -0.2480 to -0.1204) and
-0.1351 for Arabic only (95% CI -0.2209 to -0.0456). Both intervals sit below
zero, so the baseline is better on this data, not by chance.

Improvement tested on validation: negation-scope marking (`not good` becomes
`not NOT_good`) changed validation macro F1 from 0.6205 to 0.6058, a change of
-0.0147. The fix is reported as a measured failure and is off by default.

## Recommendation

Use the TF-IDF baseline. It is 0.19 macro F1 better than the transformer, about
90 times faster per review, and 150 times smaller. See `REPORT.md`.

## Reproducing it

Python 3.10. The recorded runs used one CPU core, 2 GB of RAM and no GPU.

```bash
# 1. environment
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 2. data and splits (needs internet the first time; caches under data/raw)
python data_prep.py
python check_splits.py

# 3. preprocessing tests
python tests/test_preprocessing.py

# 4. baselines (5-fold CV on the training split)
python train_baselines.py

# 5. transformer, cleaned and raw arms (CPU: about 20 minutes per arm)
python train_transformer.py --input cleaned --epochs 3 --run-name distilmbert-cleaned
python train_transformer.py --input raw     --epochs 3 --run-name distilmbert-raw
cp -r models/distilmbert-raw models/distilmbert-final

# 6. decisions and evaluation
python evaluate.py --split val
python error_analysis.py --model tfidf_word     # then tag error_type by hand
python report_error_types.py
python improve.py
python evaluate.py --split test                 # once, after the choices are frozen
python measure_latency.py
python sanity_checks.py
python pii_scan.py
```

On a slow single-core machine the training command can be stopped and restarted
with `--resume`; it continues from the newest complete checkpoint (saved every
20 steps) and the result is the same.

Seeds: 42 everywhere (sampling, split, cross-validation folds, model init,
bootstrap). Runtime: transformer 3 epochs x 1,680 rows, batch 16, max length 96,
about 20 minutes per arm on one CPU core; baselines 5-fold CV about 8 seconds;
evaluation about 30 seconds. Transformer numbers can move a little between runs
and devices even with fixed seeds; the baseline numbers reproduce exactly.

## One AI suggestion I checked

An assistant suggested adding `sublinear_tf=True` and character n-grams to the
TF-IDF vectoriser on the theory that Arabic spelling variants would make
character n-grams the stronger baseline. I ran both variants through the same
5-fold CV instead of trusting the claim, and the measured difference was 0.0004
macro F1, inside one standard deviation. The suggestion stayed in the code
because it costs nothing, but it did not become the reason to pick a model, and
the report says so. Every line here was run and checked against the printed
outputs in `outputs/`.

## Limits

- The two sources are book reviews and local-business reviews; the results
  describe those domains and not any company's customers.
- Egyptian dialect and Arabizi are rare in LABR, so the Arabic numbers are
  probably optimistic for social-media text; 2 of the 136 tagged errors are
  dialect or Arabizi.
- The transformer is trained with the lower four of six layers frozen, because
  the machine has 2 GB of RAM. That is a compute limit, not a finding about
  transformers, and it is the main reason the comparison is lopsided.
- Slices of 180 reviews per language make per-language numbers unstable by
  about +/- 0.07; the report quotes the bootstrap interval rather than treating
  small differences as real.
- `error_analysis.csv` contains short (200-character) redacted excerpts because
  the brief requires a text column; no full review text is redistributed.
