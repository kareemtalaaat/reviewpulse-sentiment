# ReviewPulse

ReviewPulse classifies Arabic and English reviews as negative, neutral or positive.
The main model is selected by training cross-validation macro F1.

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

## Results

The selected model is `tfidf_logistic_arabic_norm`. On the existing test split, its
macro F1 is 0.5269, with a bootstrap 95% interval of [0.4647, 0.5878].
Accuracy is 0.5250. The stratified dummy scores 0.2995
macro F1 on the same split. The test split was previously evaluated during project
development, so this rerun is a retrospective check.

Arabic macro F1 is 0.4920 and English macro F1
is 0.5665. See `reports/metrics.json` for class
metrics and the confusion matrix.

## Data

The dataset contains 1,120 training, 240
validation and 240 test reviews. Arabic reviews come from
LABR and English reviews from Amazon Reviews Multi. Arabic ratings 1–2, 3 and 4–5
map to negative, neutral and positive. English ratings 0–1, 2 and 3–4 map to the
same classes. The split is stratified by language and label with seed 42.
See `DATASET_CARD.md` and `LICENSES.md` for provenance and usage limits.

## Error analysis

`error_analysis.csv` contains 45 manually tagged validation
mistakes, including 22 Arabic and 23 English examples. It is UTF-8 with BOM
and sorted by predicted-class confidence. Each row includes an evidence quote,
primary error type, explanation and proposed fix. The sample is selected by
confidence within each language. Counts are descriptive of this sample.

The negation experiment changes validation macro F1 from
0.5204 to 0.5208.
The paired bootstrap interval for the difference is
[-0.0312, 0.0315].
The experiment is exploratory because the same validation examples informed the rule.
The CV-selected model remains the main model.

The copy in `reports/error_analysis.csv` contains the same rows. The older
`reports/errors_to_review.csv` and `reports/cv.json` are historical artifacts
and are not used for current model selection or error analysis.

## Transformer

The separate Colab fine-tune reached 0.4959
test macro F1. Its in-notebook baseline reached
0.5136. This is a historical comparison
with a separate baseline recipe. See `TRANSFORMER.md` and the notebook.

## Reproduce

Use Python 3.11 and run commands from the project root. The ZIP includes the
processed splits. If using Git alone, download the source data first as shown below.

```bash
python -m pip install -r requirements.txt
python -m scripts.cv_comparison
python -m scripts.validation_errors
python -m scripts.analyse_errors
python -m scripts.test_negation
python -m src.train
python -m scripts.evaluation_outputs
python -m scripts.benchmark
python -m scripts.write_summary
python -m pytest -q
```

To rebuild the splits, obtain the source data and run
`python -m scripts.build_dataset`.

```bash
python -m scripts.fetch_arabic
python -m scripts.fetch_english
python -m scripts.build_dataset
```

The English fetch requires internet access. The transformer notebook requires
its own Colab dependencies and a suitable GPU. The CPU workflow uses the
processed splits and does not retrain the transformer.

## Limits

Star ratings are imperfect sentiment labels. Arabic book reviews and English
product reviews differ in domain and length. Dialect, sarcasm and mixed opinions
can be difficult. These scores should not be used for decisions about people.
