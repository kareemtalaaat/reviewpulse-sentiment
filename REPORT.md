# ReviewPulse report

## The comparison the model is chosen from

<!-- cv:begin -->
| Model | Accuracy (mean ± sd) | Macro F1 (mean ± sd) |
| --- | --- | --- |
| tfidf_logistic_arabic_norm | 0.5143 ± 0.0219 | 0.5148 ± 0.0217 |
| tfidf_logistic_raw | 0.5062 ± 0.0229 | 0.5071 ± 0.0224 |
| tfidf_logistic_clean | 0.5054 ± 0.0230 | 0.5061 ± 0.0227 |
| tfidf_logistic_char_ngrams | 0.4946 ± 0.0361 | 0.4950 ± 0.0357 |
| dummy_stratified | 0.3196 ± 0.0054 | 0.3188 ± 0.0052 |
| dummy_most_frequent | 0.3330 ± 0.0022 | 0.1666 ± 0.0008 |

Five stratified folds on the 1,120 training rows, seed 42, accuracy and macro F1 both reported. The model is chosen from this table alone: **tfidf_logistic_arabic_norm** at macro F1 0.5148. The test set is not used for the choice.
<!-- cv:end -->


## What was asked and what was built

The brief asks for a bilingual three-class sentiment analyser: at least 800 Arabic and 800
English reviews, a documented and tested preprocessing function, a dummy baseline and a TF-IDF
baseline compared by cross-validated macro F1, a multilingual transformer fine-tune, per
language and per class evaluation with a bootstrap interval, an error analysis and a model
card.

Built: the dataset (800 + 800, three balanced classes), the preprocessing pipeline with an
ablation that measures each step, the dummy and TF-IDF baselines, five-fold cross-validation,
one test pass, per-language and per-class metrics with a 95% bootstrap interval on the
difference against the dummy, and an error file ready for tagging. The multilingual transformer
fine-tune was run separately on a Colab GPU, from `notebooks/ReviewPulse_Colab_FineTune.ipynb`; its
numbers are in `reports/metrics_transformer.json` and discussed in `TRANSFORMER.md`.

## The transformer, in one paragraph

The fine-tune (`distilbert-base-multilingual-cased`, three epochs, learning rate 2e-5, max length
96, seed 42) reached 0.5238 validation macro F1 against the baseline's 0.4969, and 0.4959 test macro
F1 against the baseline's 0.5136 on the same 240 rows. It wins on validation and loses on test, and
both differences are smaller than the noise a 240-row test set can resolve: the standard error of an
accuracy estimate at 0.50 on 240 rows is 0.032, and the test gap is 0.0177. The honest conclusion is
that the two models are level on this data, not that either is better. The test set was opened once
and not again.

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
- The transformer fine-tune exists and is reported, but on 1,120 training rows it is level with the baseline, so this is still a small-data result rather than a state-of-the-art one.
