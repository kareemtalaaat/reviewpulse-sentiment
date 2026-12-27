# Licences

Every dataset and model used by this project, what its licence allows, and the
link to its card. The last section states plainly what the combined work may be
used for.

## Datasets

### LABR - Arabic book reviews

- Source: `mohamedadaly/labr` on the Hugging Face Hub, https://huggingface.co/datasets/mohamedadaly/labr
- Upstream: LABR (Large-scale Arabic Book Reviews), 63k Goodreads reviews, used
  in Aly and Atiya (2013). The Hub card lists the licence as `unknown`; the
  dataset was released for research use.
- What we take: the `train` split, 11,760 rows with a 1-5 star label.
- What it allows: research and teaching use. It does **not** grant commercial
  use, and it does not allow redistribution of the review text.
- Consequence here: the text is not committed. `data/splits/*.csv` holds ids,
  language, label and source only, and `data_prep.py` re-downloads the source.

### Yelp review full - English business reviews

- Source: `Yelp/yelp_review_full` on the Hugging Face Hub, https://huggingface.co/datasets/Yelp/yelp_review_full
- Upstream: the Yelp Open Dataset, https://www.yelp.com/dataset, distributed
  under the Yelp Dataset Licence for academic and non-commercial use.
- What we take: a seeded streaming sample of the `train` split (3,000 rows
  drawn, 1,200 kept).
- What it allows: non-commercial research. It does not allow redistribution of
  the review text, and it requires the data not be used to build a competing
  review service.
- Consequence here: same as LABR, text is not committed.

## Models and libraries

| Component | Version | Licence |
| --- | --- | --- |
| `distilbert-base-multilingual-cased` (base model) | - | Apache-2.0, https://huggingface.co/distilbert/distilbert-base-multilingual-cased |
| transformers | 5.20.2 | Apache-2.0 |
| torch | 2.14.1 | BSD-3-Clause |
| scikit-learn | 1.7.2 | BSD-3-Clause |
| pandas | 2.3.3 | BSD-3-Clause |
| numpy | 2.2.6 | BSD-3-Clause |
| matplotlib | 3.10.9 | PSF-based (matplotlib licence) |
| datasets, accelerate, pyarrow, joblib | 5.2.0 / 1.15.0 / 25.0.1 / 1.6.0 | Apache-2.0 / Apache-2.0 / Apache-2.0 / BSD-3-Clause |

The fine-tuned weights in `models/` are not distributed with this repository.

## What the combined work may be used for

**Not commercially.** Both datasets are research-only, and the fine-tuned model
is a derivative of them, so neither the code's outputs nor a model trained on
this data can be sold or used in a commercial product without new data under a
licence that allows it. The code itself is the student's own work and can be
reused for learning.

**Redistribution.** No review text is redistributed: `predictions_*.csv` carry
ids, labels and probabilities only. `error_analysis.csv` is the one exception
required by the brief - it holds 200-character, redacted excerpts of 136
misclassified reviews so the error types can be checked. Those excerpts are for
grading and research review, not for reuse or redistribution.

**Personal data.** E-mail addresses and phone numbers were masked when the data
was prepared (`preprocessing.redact_pii`), and `pii_scan.py` checks every
committed file for either pattern. The scan reports zero matches.
