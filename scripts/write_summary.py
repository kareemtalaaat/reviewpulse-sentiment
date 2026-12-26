import json
from pathlib import Path

import pandas as pd

from scripts.cv_comparison import table_markdown


def main():
    reports = Path("reports")
    cv = pd.read_csv(reports / "cv_comparison.csv")
    choice = json.loads((reports / "cv_comparison.json").read_text(encoding="utf-8"))
    metrics = json.loads((reports / "metrics.json").read_text(encoding="utf-8"))
    experiment = json.loads((reports / "negation_experiment.json").read_text(encoding="utf-8"))
    transformer = json.loads((reports / "metrics_transformer.json").read_text(encoding="utf-8"))
    benchmark = json.loads(Path("outputs/cpu_benchmark.json").read_text(encoding="utf-8"))
    tags = pd.read_csv(reports / "error_analysis.csv", encoding="utf-8-sig")
    test = metrics["test"]
    ar = int((tags["language"] == "ar").sum())
    en = int((tags["language"] == "en").sum())
    lo, hi = test["bootstrap_ci"]
    comparison = table_markdown(cv)
    intro = f"""# ReviewPulse

ReviewPulse classifies Arabic and English reviews as negative, neutral or positive.
The main model is selected by training cross-validation macro F1.

<!-- cv:begin -->
{comparison}
<!-- cv:end -->

## Results

The selected model is `{choice['chosen_model']}`. On the existing test split, its
macro F1 is {test['macro_f1']:.4f}, with a bootstrap 95% interval of [{lo:.4f}, {hi:.4f}].
Accuracy is {test['accuracy']:.4f}. The stratified dummy scores {test['dummy_macro_f1']:.4f}
macro F1 on the same split. The test split was previously evaluated during project
development, so this rerun is a retrospective check.

Arabic macro F1 is {test['per_language']['ar']['macro_f1']:.4f} with a bootstrap 95% interval of
[{test['bootstrap_ci_by_language']['ar'][0]:.4f}, {test['bootstrap_ci_by_language']['ar'][1]:.4f}],
and English macro F1 is {test['per_language']['en']['macro_f1']:.4f} with
[{test['bootstrap_ci_by_language']['en'][0]:.4f}, {test['bootstrap_ci_by_language']['en'][1]:.4f}]
over the same {test['bootstrap_n_resamples']:,} resamples. The Arabic slice is
{test['per_language']['ar']['n']} rows, so its interval is wide and a small difference between the
languages should not be read as a stable ordering. See `reports/metrics.json` for class
metrics and the confusion matrix.

## Data

The dataset contains {metrics['rows']['train']:,} training, {metrics['rows']['val']:,}
validation and {metrics['rows']['test']:,} test reviews. Arabic reviews come from
LABR and English reviews from Amazon Reviews Multi. Arabic ratings 1–2, 3 and 4–5
map to negative, neutral and positive. English ratings 0–1, 2 and 3–4 map to the
same classes. The split is stratified by language and label with seed 42.
See `DATASET_CARD.md` and `LICENSES.md` for provenance and usage limits.

## Error analysis

`error_analysis.csv` contains the full review text and {len(tags)} manually tagged validation
mistakes, including {ar} Arabic and {en} English examples. It is UTF-8 with BOM
and sorted by predicted-class confidence. Each row includes an evidence quote,
primary error type, explanation and proposed fix. The sample is selected by
confidence within each language. Counts are descriptive of this sample.

The negation experiment changes validation macro F1 from
{experiment['baseline_macro_f1']:.4f} to {experiment['negation_macro_f1']:.4f}.
The paired bootstrap interval for the difference is
[{experiment['paired_bootstrap_ci'][0]:.4f}, {experiment['paired_bootstrap_ci'][1]:.4f}].
The experiment is exploratory because the same validation examples informed the rule.
The CV-selected model remains the main model. See
`reports/negation_experiment.md` for per-language results and
`reports/error_analysis.md` for tag counts and examples.

The copy in `reports/error_analysis.csv` contains the same rows. The older
`reports/errors_to_review.csv` and `reports/cv.json` are historical artifacts
and are not used for current model selection or error analysis.

## Transformer

The separate Colab fine-tune reached {transformer['transformer_test']['macro_f1']:.4f}
test macro F1. Its in-notebook baseline reached
{transformer['baseline_test']['macro_f1']:.4f}. This is a historical comparison
with a separate baseline recipe. See `TRANSFORMER.md` and the notebook.

## Reproduce

Python 3.11, run from the project root, seed 42 everywhere. The ZIP includes the processed
splits; a fresh clone does not, so rebuild them first (below) before the steps that read them.

Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m scripts.build_dataset
.venv\Scripts\python.exe -m src.train
```

macOS and Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m scripts.build_dataset
python -m src.train
```

The full command order, on any of the three systems:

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

The English fetch requires internet access. The transformer notebook requires its own
Colab dependencies, pinned in `requirements-transformer.txt`, and a suitable GPU; the CPU
workflow uses the processed splits and does not retrain the transformer.

Hardware and runtimes: every CPU number here was recorded on Windows 10
(Intel64 Family 6 Model 142): 0.32 s to fit the selected pipeline and 0.76 ms per single-review
prediction over 100 validation reviews, both in `outputs/cpu_benchmark.json`. The whole CPU
script chain runs in under a minute on that machine. The transformer was trained on a Colab T4
GPU over three epochs; `TRANSFORMER.md` records the settings.

`predict.py` prints one JSON line per review with the three probabilities and sets
`low_confidence` (with a warning string) when the top probability is below 0.5, so a review that
sits between classes is flagged for a human rather than trusted.

## Limits

Star ratings are imperfect sentiment labels. Arabic book reviews and English
product reviews differ in domain and length. Dialect, sarcasm and mixed opinions
can be difficult. These scores should not be used for decisions about people.
"""
    Path("README.md").write_text(intro, encoding="utf-8")
    report = f"""# ReviewPulse report

## Model selection

<!-- cv:begin -->
{comparison}
<!-- cv:end -->

The two dummies and four TF-IDF variants use the same stratified folds on
training data. The vectorizer is fitted inside each fold. The highest mean
macro F1 determines the model. Validation ablation is diagnostic.

## Test results

The selected model scores {test['macro_f1']:.4f} macro F1 and
{test['accuracy']:.4f} accuracy on {test['n']} existing test rows. The
bootstrap 95% interval for macro F1 is [{lo:.4f}, {hi:.4f}]. The difference
against the stratified dummy is {test['difference_vs_dummy']:+.4f}, with
interval [{test['difference_ci'][0]:.4f}, {test['difference_ci'][1]:.4f}].
The final fit uses training and validation rows. This test split was
previously evaluated, so the result is a retrospective check.

| Class | Precision | Recall | F1 |
| --- | --- | --- | --- |"""
    for name, row in test["per_class"].items():
        report += f"\n| {name} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} |"
    report += f"""

## Validation errors

The hand-tagged sample contains {len(tags)} mistakes, {ar} Arabic and {en} English.
Read `reports/error_analysis.md` for counts, quotes and proposed fixes.
The CSV is sorted by confidence. The analysis uses a model fitted on training
rows only. The sample is selected by confidence within language.

## Tested fix

Negation marking changes validation macro F1 by {experiment['difference']:+.4f}.
The paired bootstrap 95% interval is
[{experiment['paired_bootstrap_ci'][0]:.4f}, {experiment['paired_bootstrap_ci'][1]:.4f}].
See `reports/negation_experiment.md`. The same validation errors informed the
rule, so this experiment is exploratory. The test split was not used for it.

## Transformer and limits

The historical Colab run and its separate baseline are in `TRANSFORMER.md`.
The comparison table and confusion matrices are in `outputs/results_table.csv`
and `outputs/confusion_matrices.png`. Class and language metrics are in
`outputs/results_by_class_language.csv`.
The dataset is small and source domains differ by language. Star ratings can
disagree with the tone of the text. The model card describes intended use.
"""
    Path("REPORT.md").write_text(report, encoding="utf-8")
    card = f"""# Model card: ReviewPulse

## Model

The selected model is `{choice['chosen_model']}`, a word TF-IDF pipeline
with Arabic normalization and balanced logistic regression. It predicts
negative, neutral or positive from review text. The final fit uses
{metrics['rows']['fit']:,} training and validation rows. The saved artifact is a joblib pipeline
of about 0.5 MB: a word TF-IDF matrix over the vocabulary seen in training plus a multinomial
logistic regression, with no embedding table and no GPU requirement.

## Evaluation

Training cross-validation macro F1 is {choice['chosen_macro_f1']:.4f}.
The retrospective test macro F1 is {test['macro_f1']:.4f}, with a bootstrap
95% interval of [{lo:.4f}, {hi:.4f}]. Accuracy is {test['accuracy']:.4f}.
Arabic and English test macro F1 are {test['per_language']['ar']['macro_f1']:.4f}
and {test['per_language']['en']['macro_f1']:.4f}, respectively.
The class metrics are in `reports/metrics.json`.

## Recommendation

Use the CPU baseline for local exploratory sorting. On the recorded machine,
single-review prediction averaged {benchmark['single_review_ms_mean']:.2f} ms over
{benchmark['validation_reviews']} validation reviews. Hardware and platform are
recorded in `outputs/cpu_benchmark.json`. This is a local measurement.
The transformer has separate GPU training and inference requirements. Comparable
latency and operating cost have not been measured. Local scoring keeps review
text on the machine. Check the source terms in `LICENSES.md` before deployment.

## Intended use and limits

Use for exploratory review sorting with human review. The training sources
are book and product reviews. Performance on customer service messages,
dialects and sarcasm is unverified. Ratings can differ from textual sentiment.
The existing test split was previously evaluated. No fairness assessment
across protected groups is available.
"""
    Path("MODEL_CARD.md").write_text(card, encoding="utf-8")


if __name__ == "__main__":
    main()
