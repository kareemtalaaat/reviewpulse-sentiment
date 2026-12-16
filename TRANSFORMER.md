# The fine-tune that was not run

The brief asks for a fine-tuned multilingual transformer next to the TF-IDF baseline.
The plan below is complete and the code path is specified; it was **not executed** on this
machine, and no transformer numbers appear anywhere in this repository.

## Why not

The build machine has one CPU core, about 1 GB of RAM and no GPU. A multilingual model
such as `xlm-roberta-base` (about 1.1 GB of weights before activations and optimiser
state) cannot be loaded here, let alone trained. Reporting a fine-tune that did not
happen, or a number from a tutorial, would make the rest of the report worthless.

## What it needs

| Resource | Minimum for a useful run | This machine |
| --- | --- | --- |
| GPU | 1 x 16 GB (T4 or better), ~10-15 min for 2 epochs on 10,000 rows | none |
| RAM | 12-16 GB host | ~1 GB |
| Disk | ~5 GB for weights and checkpoints | fine |

A free Kaggle or Colab GPU notebook covers this in about ten minutes of wall time.

## The plan, fixed before running

- Model: `xlm-roberta-base` (multilingual, covers Arabic and English with one tokeniser;
  `bert-base-multilingual-cased` is the fallback).
- Data: the same `data/processed/` splits from `scripts/build_dataset.py`, so the baseline
  and the transformer are scored on the same test rows. No new split.
- Training subset: 10,000 rows sampled from train, stratified by (language, label), 2
  epochs, learning rate 2e-5, batch 16, max length 128. The subset size and the epoch
  count would be stated in the report, not hidden behind "fine-tuned".
- Selection: validation macro F1 after each epoch; keep the best epoch. The test set is
  scored once, at the end, for both models.
- Reported back: `metrics.json` (overall and per-language macro F1, per-class precision and
  recall, confusion matrix, bootstrap CI on the same 1,000 resamples), plus
  `errors_to_review.csv` for the transformer so the two error sets can be compared.

## What the small scale would and would not support

- Would support: whether a multilingual transformer beats a TF-IDF baseline on this data
  at all, and by how much on Arabic versus English.
- Would not support: a claim about a full-data fine-tune, a claim about a larger model, or
  a production latency or cost figure.

## Where the code would go

`src/train_transformer.py`, same interface as `src/train.py` (config-driven, writes
`reports/metrics_transformer.json`), so the comparison is a file diff rather than a
narrative.
