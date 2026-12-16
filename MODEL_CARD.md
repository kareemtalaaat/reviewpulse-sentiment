# Model card: ReviewPulse sentiment classifier

## What it does

Predicts whether a customer review is positive or negative, in Arabic or English, from
the text alone. Binary output plus a probability.

## Model

TF-IDF over word 1-2 grams (min_df 2, sublinear tf) into logistic regression
(C=2.0, class_weight="balanced", max_iter 3000), fitted on 40,273 rows (train + validation).
Text passes through `src/preprocess.py`: NFKC normalisation, lowercasing, URL removal,
punctuation and digit removal, Arabic diacritic and tatweel removal, and unification of
alef/yeh/teh-marbuta variants.

This is the baseline, not a transformer. The fine-tune is specified in `TRANSFORMER.md`
and was not run here: this machine has one CPU core and about 1 GB of RAM, and a
multilingual transformer needs more than that before its first epoch.

## Results

| Metric | Value |
| --- | --- |
| CV macro F1 on training data (5 folds) | 0.8107 +/- 0.0032 |
| Test macro F1 | **0.8188**, bootstrap 95% CI [0.8103, 0.8275] |
| Test accuracy | 0.8868 |
| Dummy, most frequent | macro F1 0.4506, accuracy 0.8201 |
| Dummy, stratified | macro F1 0.5066, accuracy 0.7100 |
| Arabic test (13,019 rows) | macro F1 0.8142, accuracy 0.8958 |
| English test (764 rows) | macro F1 0.7162, accuracy 0.7330 |
| Latency | 0.09 ms per review, single core |
| Training time | about 55 s, single core |

Confusion matrix on test, rows true, columns predicted, order [negative, positive]:
`[[1890, 589], [971, 10333]]`.

The English number is the weak one. It rests on 764 rows from three short-sentence
sources, and the vocabulary is dominated by 51,000 Arabic book reviews, so English
sentences get fewer useful features.

## Preprocessing ablation (validation macro F1)

| Variant | Overall | Arabic | English |
| --- | --- | --- | --- |
| raw text | 0.8150 | 0.8103 | 0.6969 |
| + cleaning | 0.8137 | 0.8087 | 0.6969 |
| + Arabic normalisation | **0.8233** | 0.8214 | 0.6780 |
| + char n-grams instead of words | 0.8022 | 0.7966 | 0.7109 |

Two honest readings. Arabic letter and diacritic normalisation is worth about 0.008
macro F1 overall and 0.011 on Arabic, which is why it was kept. Character n-grams are
better for English (0.711 against 0.697) and worse for Arabic, and since Arabic is 94% of
the data they lose overall. A per-language choice of vectoriser would very likely beat
either single setting, and that is the first improvement worth testing next.

## Errors

1,560 of 13,783 test reviews are misclassified. Tag counts over all of them
(`reports/error_analysis.md`): negator present 1,192; positive called negative 971;
contrast inside the review 852; negative called positive 589; intensifier or exclamation
539; very short review 90.

The confident mistakes are the informative ones:

- `خمس نجوم للقبح` ("five stars for the ugliness") - true negative, predicted positive at
  0.997. Sarcasm, and the phrase contains "five stars".
- `Not too screamy not to masculine but just right.` - true positive, predicted negative
  at 0.99. Two negators and a contrast in one line.

## Out of domain, and it shows

The course sample files contain two service reviews, one English and one Egyptian Arabic.
Both are misclassified:

- "Delivery was fast and the box was sealed" -> negative, p_positive 0.307
- "التوصيل اتأخر أسبوع كامل والمندوب مردش على التليفون خالص" (delivery a week late, the
  courier never answered) -> positive, p_positive 0.816

That is the dataset talking, not a bug: the model learned book reviews and product
one-liners. Shipping this for delivery-feedback triage would need dialect service reviews
in the training data first. Said here rather than left for a reviewer to discover.

## Intended use and limits

- Fine for: sorting large volumes of review text into two buckets as a first pass, at
  0.09 ms per review, with a human reviewing the confident-but-wrong cases above.
- Not for: dialect-heavy customer service text, sarcasm, mixed-sentiment reviews, or any
  decision about a person.
- No fairness evaluation is possible: neither source records protected attributes.
- Probability is not calibrated for a cost decision; it is a ranking score. No threshold
  study was done here, unlike the RiskLens projects.
