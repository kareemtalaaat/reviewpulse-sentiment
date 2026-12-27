# ReviewPulse Bilingual Sentiment Analyzer - report

Two pages. Every number below is printed by a script in this repository; the
source file is named in brackets.

## What was compared

Negative / neutral / positive sentiment on 2,400 public Arabic and English
reviews (1,200 per language, 400 per class), split 1,680 train / 360 validation
/ 360 test, stratified by language and label with seed 42 [outputs/split_summary.csv].
Star ratings map to labels with one rule for both sources: 1-2 negative, 3
neutral, 4-5 positive. Four models were built as scikit-learn pipelines with the
vectoriser fitted inside the training folds: a most-frequent dummy, word 1-2
gram TF-IDF with logistic regression, character 3-5 gram TF-IDF with logistic
regression, and distilbert-base-multilingual-cased fine-tuned with the Hugging
Face Trainer.

## Results

Test split, scored once after every choice was frozen [outputs/results_table_test.csv]:

| Model | Accuracy | Macro F1 | Arabic F1 (n=180) | English F1 (n=180) |
| --- | --- | --- | --- | --- |
| Dummy | 0.3333 | 0.1667 | 0.1667 | 0.1667 |
| TF-IDF word | 0.6111 | 0.6115 | 0.5287 | 0.6939 |
| TF-IDF character | 0.6167 | **0.6175** | 0.5838 | 0.6488 |
| Multilingual transformer | 0.4278 | 0.4259 | 0.3937 | 0.4488 |

Per-class F1 on test for the selected baseline: negative 0.6721, neutral
0.5484, positive 0.6140 [outputs/classification_report_tfidf_word_test.txt].
Neutral is the weakest class for every model, as expected: a 3-star review is
usually mixed rather than neutral, and the text carries no marker for the
boundary.

Baseline choice was made on 5-fold cross-validation of the training split only:
word 0.5663 +/- 0.0328, character 0.5667 +/- 0.0352, dummy 0.1667
[outputs/baseline_cv.csv]. The two TF-IDF variants differ by 0.0004, inside one
standard deviation, so the pre-declared rule (inside one standard deviation the
cheaper model wins) selected the word model. The test set does not confirm that
choice - the character model is 0.006 higher there - and this report does not
pretend otherwise: on this data the two are the same model for practical
purposes.

The transformer's input was decided by measurement, not assumption: with the
same budget, raw text scored 0.4719 validation macro F1 and cleaned text 0.4605
[outputs/transformer_input_ablation.csv].

## Per-language findings

The baseline is 0.165 macro F1 better in English (0.6939) than in Arabic
(0.5287). Arabic reviews in this corpus are longer, more literary, and lean on
phrases whose polarity is carried by idiom rather than by a single adjective.
Character n-grams recover part of that gap (Arabic 0.5838 against 0.5287 for
word n-grams) but lose more in English, which is why the two land in the same
place overall. With 180 reviews per language, the per-language differences carry
roughly +/- 0.07 of sampling noise, so only the Arabic-versus-English gap is
large enough to read as a finding.

## Bootstrap

1,000 paired resamples, the same resampled rows for both models, fixed seed
[outputs/bootstrap_test.json]. Transformer minus the selected baseline: -0.1856
overall, 95% interval -0.2480 to -0.1204; Arabic only -0.1351, 95% interval
-0.2209 to -0.0456. Both intervals sit entirely below zero, so on this data the
baseline is better and the difference is not chance. The interval is wide
because 360 test rows is not much; a real deployment would need more data before
quoting a number to anyone.

## Error analysis

136 misclassified validation reviews were tagged by hand, 84 Arabic and 52
English, sorted by model confidence from highest to lowest, saved as utf-8-sig
[error_analysis.csv, outputs/error_type_counts.csv]. Counts: subtle wording 63,
mixed sentiment 29, label noise 24, very short 8, sarcasm 5, negation 5, dialect
or Arabizi 2.

**Subtle wording (63).** The polarity is carried by understated literary or
business phrasing that a bag-of-words model does not weight.
- `ar-cfa1089da6d0` (positive, predicted neutral): "غدت من رواياتي المفضلة . أحب هذا الرجل الطاهر ، بهية كلماته و رقيقة تراكيب جُمله" - explicit praise in a register the model has not learned.
- `en-d552e3151058` (positive, predicted neutral): "I really liked this food. I'm not Indian, but my boyfriend is. He liked it too!"
Proposed fix: add a sentiment-lexicon feature (weighted polarity counts) alongside TF-IDF, which gives understated praise a direct signal.

**Mixed sentiment (29).** Both praise and complaint in one review, so a single
label is a coin flip.
- `ar-e727a55a8d04` (neutral, predicted positive): "كتاب جميل ... لكن هتفضل عندى مشكلة مع العامية" - praise followed by a reservation.
- `en-c115a27b0cbc` (negative, predicted neutral): "Service was excellent. The menu offerings were spotty."
Proposed fix: model this as a two-output problem (positive evidence and negative evidence separately) or add a mixed class; both need more labelled mixed examples than 360 validation rows give.

**Label noise (24).** The stars and the words disagree.
- `ar-036260b17366` (negative, predicted positive): "اول روايه قرأتها :)))) جميلة جان فالجان رمز للمجتمع اللى الظروف بتتغير من حواليه" - a clearly positive sentence labelled negative.
- `ar-7eace4cdd933` (negative, predicted positive): "من الروايات التي قرأتها لأكون حولها رؤية نقدية . وقد كان ." - no polarity at all.
Proposed fix: a confidence filter on the training labels (drop or down-weight rows whose text polarity and star label disagree by more than one step). Not applied here because it changes the training set, and the brief forbids deleting hard rows to improve a score.

## The improvement that was tested

From the negation rows, the fix tried was negation-scope marking: the two tokens
after a negation cue get a `NOT_` prefix, so "not good" and "good" stop sharing a
feature. Retrained on the training split and scored on validation only, it moved
macro F1 from 0.6205 to 0.6058, a change of -0.0147 [outputs/improvement_val.csv].
It is reported as a measured failure and left off by default. The likely reason
is that the marking doubles the vocabulary of a small corpus, so the model loses
more from sparsity than it gains from the negation signal.

## Recommendation

Ship the TF-IDF baseline. It is 0.19 macro F1 better than the transformer on
identical test rows, and the interval says that gap is real. It is also far
cheaper: 0.5 ms per review against 44.2 ms, and 3.7 MB against 544.2 MB
[outputs/latency.json]. Both run on a CPU, so there is no GPU cost for either.
Privacy: the baseline keeps a sparse vocabulary, not text, but it still has to
be trained on the reviews, so it carries the same data-handling duty as the
transformer; neither sends anything to a third party at prediction time. Licence:
the baseline's components are BSD-3 and Apache-2.0, the transformer is Apache-2.0,
and the data is research-only, so the combined work is not cleared for commercial
use (see `LICENSES.md`).

The transformer is worth revisiting only with more data and a GPU: with 1,680
training rows and four of six encoder layers frozen to fit 2 GB of RAM, this run
is a test of the pipeline, not of what a multilingual encoder can do.

## What was decided before the test set was opened

Split design and sampling, label mapping, the preprocessing function, the
cross-validation scheme, the baseline selection rule, the transformer
configuration, and the raw-versus-cleaned choice. After the test scoring, nothing
was changed.
