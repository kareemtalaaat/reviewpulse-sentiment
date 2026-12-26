# ReviewPulse report

## Model selection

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

The two dummies and four TF-IDF variants use the same stratified folds on
training data. The vectorizer is fitted inside each fold. The highest mean
macro F1 determines the model. Validation ablation is diagnostic.

## Test results

The selected model scores 0.5269 macro F1 and
0.5250 accuracy on 240 existing test rows. The
bootstrap 95% interval for macro F1 is [0.4647, 0.5878]. The difference
against the stratified dummy is +0.2274, with
interval [0.1467, 0.3137].
The final fit uses training and validation rows. This test split was
previously evaluated, so the result is a retrospective check.

| Class | Precision | Recall | F1 |
| --- | --- | --- | --- |
| negative | 0.6098 | 0.6250 | 0.6173 |
| neutral | 0.3908 | 0.4250 | 0.4072 |
| positive | 0.5915 | 0.5250 | 0.5563 |

## Validation errors

The hand-tagged sample contains 45 mistakes, 22 Arabic and 23 English.
Read `reports/error_analysis.md` for counts, quotes and proposed fixes.
The CSV is sorted by confidence. The analysis uses a model fitted on training
rows only. The sample is selected by confidence within language.

## Tested fix

Negation marking changes validation macro F1 by +0.0004.
The paired bootstrap 95% interval is
[-0.0312, 0.0315].
See `reports/negation_experiment.md`. The same validation errors informed the
rule, so this experiment is exploratory. The test split was not used for it.

## Transformer and limits

The historical Colab run and its separate baseline are in `TRANSFORMER.md`.
The comparison table and confusion matrices are in `outputs/results_table.csv`
and `outputs/confusion_matrices.png`. Class and language metrics are in
`outputs/results_by_class_language.csv`.
The dataset is small and source domains differ by language. Star ratings can
disagree with the tone of the text. The model card describes intended use.
