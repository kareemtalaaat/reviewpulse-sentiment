# Model card - ReviewPulse bilingual sentiment classifier

## Model

`distilbert-base-multilingual-cased` with a three-label classification head,
fine-tuned for Arabic and English customer-review sentiment (negative, neutral,
positive). Base model: Hugging Face `distilbert-base-multilingual-cased`,
Apache-2.0. 135.0M parameters in total, 14.8M trained: the embedding matrix and
the first four of six encoder layers are frozen, the top two layers and the
classification head are trained. Maximum sequence length 96 tokens.

Two fine-tunes were run with the same budget, one on cleaned text and one on raw
text; raw text scored better on validation (macro F1 0.4719 against 0.4605) and
the raw-text run is the one saved as `models/distilmbert-final`.

## Training data

| Source | Language | Rows used | Licence |
| --- | --- | --- | --- |
| LABR (`mohamedadaly/labr`, 1-5 star book reviews) | Arabic | 1,200 | research use only |
| Yelp review full (`Yelp/yelp_review_full`, 1-5 star business reviews) | English | 1,200 | Yelp Open Dataset licence, non-commercial |

Label mapping: 1-2 stars negative, 3 stars neutral, 4-5 stars positive. Rows
with no letters after cleaning and duplicate texts were removed before sampling.
Training used 1,680 rows (840 per language), validation 360, test 360. The data
files are not redistributed with this repository; `data_prep.py` rebuilds them.

## Metrics

Test split, 360 rows (180 Arabic, 180 English), scored once:

| Metric | Value |
| --- | --- |
| Accuracy | 0.4278 |
| Macro F1 | 0.4259 |
| Weighted F1 | 0.4259 |
| Macro F1 Arabic (n=180) | 0.3937 |
| Macro F1 English (n=180) | 0.4488 |
| F1 negative / neutral / positive | 0.3897 / 0.4170 / 0.4711 |

The selected TF-IDF baseline reaches 0.6115 macro F1 on the same rows. The
transformer is the weaker model on this data; the paired bootstrap puts the
difference at -0.1856 (95% CI -0.2480 to -0.1204).

Validation curve (macro F1 at each 20-step evaluation): 0.349, 0.367, 0.276,
0.379, 0.336, 0.328, 0.404, 0.448, 0.428, 0.444, 0.408, 0.450, 0.461, 0.450,
0.445, 0.451, 0.461. The best checkpoint was taken at the end of training.

## Known failures

- Understated or literary wording (63 of 136 tagged validation errors): praise
  expressed as a description is often read as neutral.
- Mixed reviews (29): one review holding both praise and a complaint gets a
  single label, which is a coin flip.
- Label noise in the sources (24): star ratings that disagree with the words.
- Very short reviews (8), sarcasm (5), missed negation (5), Egyptian dialect and
  Arabizi (2).
- Neutral is the weakest class overall (F1 0.4170), as expected from the mapping.

## Intended use

Comparing approaches on public review data, and as a teaching example of a
leakage-safe bilingual text pipeline. Suitable for research and coursework.

## Out of scope

- Any commercial use: the training data licences are research-only.
- Screening real customers' reviews, moderating content, or any decision that
  affects a person, without human review and retraining on in-domain data.
- Dialect-heavy social media text: Egyptian dialect and Arabizi are rare in the
  training data and the Arabic scores do not transfer to them.
- Languages other than Arabic and English, and text longer than 96 tokens (the
  tail is truncated).

## Limitations

- Four of six encoder layers frozen to fit a 2 GB CPU machine; the model is
  under-trained compared with a full fine-tune on a GPU.
- 1,680 training rows is small for a transformer; results vary slightly between
  runs and devices even with a fixed seed.
- Per-language slices of 180 rows carry about +/- 0.07 of sampling noise.
- Book reviews and restaurant reviews are not the same distribution as a
  retailer's support inbox.
