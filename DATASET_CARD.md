# Dataset card: ReviewPulse bilingual reviews

## What it is

54,056 labelled reviews in two languages, assembled from two public sources by
`scripts/build_dataset.py`. Nothing was scraped by hand and nothing was relabelled
by a model.

| Part | Source | Rows | Labels |
| --- | --- | --- | --- |
| Arabic | LABR, Large-scale Arabic Book Reviews (Goodreads, 2013) | 51,056 | 1-2 stars -> negative, 4-5 -> positive |
| English | UCI Sentiment Labelled Sentences (Amazon, IMDb, Yelp) | 3,000 | 0 -> negative, 1 -> positive |

## Label mapping, stated plainly

- LABR gives a 1-5 star rating. **1-2 become negative, 4-5 become positive, and 3 is
  dropped**: 12,201 reviews, about 19% of the file. A 3-star review is not a weak
  positive, it is undecided, and folding it into either class would teach the model a
  boundary the reviewer never drew.
- The English files give a binary label directly. No mapping was invented.
- The two sources use different label vocabularies (stars vs binary), so the mapping
  above is the only place the two are joined. `scripts/build_dataset.py` is the record.

## Split

70 / 15 / 15 stratified by (language, label), seed 42: 37,839 train, 2,434 validation,
13,783 test. Both languages and both classes appear in every split, so the per-language
numbers are not an artefact of a split that put one language in one place. The test set
was scored once.

## Class balance

Positive 44,332, negative 9,724: 4.6 to 1, and the imbalance is not spread evenly. Arabic
is 5.2 to 1 positive while English is exactly 1 to 1 by construction. A model that learns
"positive" as the default does well on Arabic accuracy and badly on Arabic macro F1,
which is why macro F1 is the headline metric and `class_weight="balanced"` is set.

## Licence check

- **UCI Sentiment Labelled Sentences**: made available for research use via the UCI
  Machine Learning Repository; the archive carries no separate restrictive licence file,
  and it is widely redistributed for teaching. The sentences are short review fragments.
- **LABR**: the GitHub repository `mohamedadaly/LABR` is published under GPL-2.0, but the
  review text itself was harvested from Goodreads in 2013 and Goodreads' own terms govern
  the text, not the repository's code licence. **This is the honest limit of the check:**
  the code licence is clear, the text provenance is a research-use argument, not a
  commercial clearance. Anything shipped commercially should replace this part of the
  dataset with reviews the operator owns or has licensed.
- Neither source contains names, emails or account identifiers in the columns used here
  (LABR's user and book ids are dropped at load time; only the text and rating are kept).

## Known biases

- **Domain**: book reviews (Arabic) and product/restaurant/film one-liners (English). A
  delivery complaint in Egyptian dialect is out of domain, and the model gets it wrong;
  see the two examples in `MODEL_CARD.md`.
- **Dialect**: LABR is mostly Modern Standard Arabic with some dialect. Egyptian and Gulf
  dialect markers are underrepresented.
- **Length**: Arabic reviews are long, English sentences are one line. Length alone is
  partly predictive, which is a shortcut the model can use.
- **Stars are not sentiment**: a 1-star review can be a rant about the delivery, and a
  5-star review can be sarcastic. The label is the rating, not a human judgement of tone.
