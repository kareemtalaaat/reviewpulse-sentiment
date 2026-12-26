# Dataset card: ReviewPulse bilingual reviews

## What it is

1,600 labelled reviews in two languages, assembled by `scripts/build_dataset.py`.
Labels come from the original ratings.

| Part | Source | Rows | Labels |
| --- | --- | --- | --- |
| Arabic | LABR, Arabic book reviews | 800 | 1–2 -> negative, 3 -> neutral, 4–5 -> positive |
| English | Amazon Reviews Multi | 800 | 0–1 -> negative, 2 -> neutral, 3–4 -> positive |

## Label mapping, stated plainly

- LABR gives a 1–5 star rating. Three-star reviews are retained as neutral.
- The English source uses labels 0–4, mapped to three classes as shown above.
- `scripts/build_dataset.py` records both mappings.

## Split

70 / 15 / 15 stratified by (language, label), seed 42: 1,120 train, 240 validation
and 240 test. Both languages and all classes appear in every split. The test
split was evaluated during earlier project development.

## Class balance

The sample contains 534 negative, 532 neutral and 534 positive reviews.
Macro F1 gives each class equal weight. Real review streams may have a different balance.

## Licence check

- **Amazon Reviews Multi**: see `LICENSES.md` for provenance and usage limits.
- **LABR**: the GitHub repository `mohamedadaly/LABR` is published under GPL-2.0, but the
  review text itself was harvested from Goodreads in 2013 and Goodreads' own terms govern
  the text, not the repository's code licence. **This is the honest limit of the check:**
  the code licence is clear, the text provenance is a research-use argument, not a
  commercial clearance. Anything shipped commercially should replace this part of the
  dataset with reviews the operator owns or has licensed.
- LABR user and book IDs are dropped at load time. Free text may contain
  personal information and should be reviewed before sharing.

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
