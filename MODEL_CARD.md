# Model card: ReviewPulse sentiment classifier

## What it does

Classifies a customer review as negative, neutral or positive, in Arabic or English, from the
text alone. Output is one of three labels with a probability for each.

## Model

TF-IDF character n-grams (2 to 5, min_df 2, sublinear tf) into logistic regression
(C=2.0, class_weight balanced, max_iter 3000), fitted on 1,360 rows (train plus validation).
Text passes through `src/preprocess.py`: NFKC normalisation, lowercasing, URL and punctuation
removal, Arabic diacritic and tatweel removal, and unification of alef, yeh and teh-marbuta
variants.

This is the baseline the brief asks for, not the transformer. The fine-tune is specified in
`TRANSFORMER.md` and was not run: one CPU core and about 1 GB of RAM cannot hold a
multilingual transformer.

## Training data

800 Arabic reviews from LABR (Goodreads, 2013) and 800 English reviews from Amazon Reviews
Multi. Stars 1-2 negative, 3 neutral, 4-5 positive for Arabic; 0-1, 2, 3-4 for English. The
licence position for both is in `LICENSES.md`, including the part that is not a clean
commercial clearance.

## Results

| Metric | Value |
| --- | --- |
| CV macro F1 on training data (5 folds) | 0.4950 +/- 0.0357 |
| Test macro F1 (240 rows) | 0.5558, 95% CI [0.4901, 0.6158] |
| Test accuracy | 0.5583 |
| Dummy baseline, test macro F1 | 0.2995 |
| Difference against the dummy | +0.2563, CI [0.1679, 0.3424] |
| Arabic test | macro F1 0.5286 (n = 120) |
| English test | macro F1 0.5837 (n = 120) |
| Latency | about 0.1 ms per review, single core |
| Training time | about 10 s, single core |

Per class: negative F1 0.643, neutral 0.436, positive 0.588. Confusion matrix, rows true and
columns predicted in the order negative, neutral, positive: `[[55, 16, 9], [27, 34, 19], [9, 26, 45]]`.

## Limitations

- **Neutral is the weak class.** A lukewarm review shares most of its vocabulary with a
  positive one, and a bag-of-words model has nothing else to go on.
- **240 test rows.** The bootstrap interval is wide, and small differences between variants
  are not meaningful at this size.
- **Out of domain.** The Arabic source is book reviews and the English source is product
  reviews. Service complaints in Egyptian dialect are out of domain for both.
- **No fairness evaluation** is possible: neither source records protected attributes.
- **Probabilities are not calibrated** for a cost decision; they rank, they do not price.

## Intended use

First-pass sorting of review text into three buckets with a human reviewing the neutral ones,
which the model gets wrong most often. Not for dialect-heavy customer service text, sarcasm,
or any decision about a person.
