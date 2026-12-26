# Model card: ReviewPulse

## Model

The selected model is `tfidf_logistic_arabic_norm`, a word TF-IDF pipeline
with Arabic normalization and balanced logistic regression. It predicts
negative, neutral or positive from review text. The final fit uses
1,360 training and validation rows. The saved artifact is a joblib pipeline
of about 0.5 MB: a word TF-IDF matrix over the vocabulary seen in training plus a multinomial
logistic regression, with no embedding table and no GPU requirement.

## Evaluation

Training cross-validation macro F1 is 0.5148.
The retrospective test macro F1 is 0.5269, with a bootstrap
95% interval of [0.4647, 0.5878]. Accuracy is 0.5250.
Arabic and English test macro F1 are 0.4920
and 0.5665, respectively.
The class metrics are in `reports/metrics.json`.

## Recommendation

Use the CPU baseline for local exploratory sorting. On the recorded machine,
single-review prediction averaged 0.76 ms over
100 validation reviews. Hardware and platform are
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
