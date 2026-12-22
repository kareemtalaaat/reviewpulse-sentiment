# ReviewPulse report

## What was asked and what was built

The brief asks for a bilingual three-class sentiment analyser: at least 800 Arabic and 800
English reviews, a documented and tested preprocessing function, a dummy baseline and a TF-IDF
baseline compared by cross-validated macro F1, a multilingual transformer fine-tune, per
language and per class evaluation with a bootstrap interval, an error analysis and a model
card.

Built: the dataset (800 + 800, three balanced classes), the preprocessing pipeline with an
ablation that measures each step, the dummy and TF-IDF baselines, five-fold cross-validation,
one test pass, per-language and per-class metrics with a 95% bootstrap interval on the
difference against the dummy, and an error file ready for tagging. Not built: the transformer
fine-tune, which needs a GPU this machine does not have; the plan is in `TRANSFORMER.md` and no
number is claimed for it.

## Results

| Metric | Value |
| --- | --- |
| CV macro F1 (train, 5 folds) | 0.4950 +/- 0.0357 |
| Test macro F1 (240 rows) | 0.5558, CI [0.4901, 0.6158] |
| Dummy baseline, test macro F1 | 0.2995 |
| Difference vs dummy | +0.2563, CI [0.1679, 0.3424] |
| Arabic / English test macro F1 | 0.5286 / 0.5837 |
| Accuracy | 0.5583 |

## What the numbers say

Three classes is a much harder problem than two, and the neutral class carries most of the
difficulty: F1 0.436 for neutral against 0.643 for negative and 0.588 for positive. The
confusion matrix shows neutral reviews being pulled towards whichever side of the review
dominates the text, which is exactly what a bag-of-words model cannot resolve.

The baseline still earns its place: +0.2563 macro F1 over a stratified dummy, with a bootstrap
interval that stays clear of zero.

## Honest limits

- 240 test rows is small. The interval is correspondingly wide, and a two-point difference
  between variants is not meaningful at this size.
- The Arabic source is book reviews and the English source is product reviews. A delivery
  complaint in Egyptian dialect is out of domain for both, and the model gets such text wrong.
- The transformer fine-tune is missing, so this is a baseline result, not a state-of-the-art one.
