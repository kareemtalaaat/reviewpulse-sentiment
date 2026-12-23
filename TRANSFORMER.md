# The fine-tune, and what it did and did not show

The brief asks for a multilingual transformer fine-tune next to the TF-IDF baseline. It has now
been run, on a Colab T4 GPU, by the person who owns this account. Every number below comes from
`reports/metrics_transformer.json`, which the run wrote; nothing here is rounded into something it
is not, and the numbers that are unflattering are in the same table as the rest.

The notebook is `notebooks/ReviewPulse_Colab_FineTune.ipynb`. It is the file that ran.

## The recipe, exactly

| Setting | Value |
| --- | --- |
| Model | `distilbert-base-multilingual-cased`, fresh three-class head |
| Seed | 42 |
| Epochs | 3 |
| Learning rate | 2e-5 |
| Batch size | 16 |
| Max length | 96 tokens |
| Train / validation / test rows | 1,120 / 240 / 240, the same splits the baseline uses |
| Selection | best validation macro F1, evaluated after every epoch |
| Test set | scored once, at the end, for both models |

## Results on the test set, both models, the same 240 rows

| Model | Macro F1 | Accuracy | Arabic macro F1 | English macro F1 |
| --- | --- | --- | --- | --- |
| TF-IDF baseline, trained inside the same run | 0.5136 | 0.5125 | 0.4656 | 0.5609 |
| Multilingual transformer fine-tune | **0.4959** | 0.4958 | 0.4270 | 0.5504 |

On validation the order reverses:

| Model | Validation macro F1 | Validation accuracy |
| --- | --- | --- |
| TF-IDF baseline | 0.4969 | 0.4958 |
| Multilingual transformer fine-tune | **0.5238** | 0.5250 |

Per-epoch validation, from the same file:

| Epoch | Validation macro F1 | Validation accuracy | Validation loss |
| --- | --- | --- | --- |
| 1 | 0.2797 | 0.3708 | 1.0818 |
| 2 | 0.4957 | 0.4958 | 1.0136 |
| 3 | 0.5238 | 0.5250 | 0.9959 |

## The honest reading

**The fine-tune beats the baseline on validation by 0.0269 and loses to it on test by 0.0177.**
Both differences are inside the noise a 240-row test set can resolve, and this is the part of the
report worth reading carefully.

The test set has 240 rows, 80 per class. At an accuracy near 0.50 the standard error of an accuracy
estimate on 240 rows is `sqrt(0.25 / 240) = 0.032`. The entire test gap is 0.0177 macro F1, about
half of one standard error. The validation gap is 0.0269, of the same size in the other direction.
So the correct statement is not "the transformer is worse" and not "the transformer is better": it
is that **these two models are level on this data, and the test set is too small to separate them.**

The repository's own tuned baseline reaches 0.5558 test macro F1 with a 95% bootstrap interval of
[0.4901, 0.6158] on the same 240 rows. That interval is about ±0.06 wide, which is three times the
gap being argued about. A submission that claimed the transformer had won, or lost, on the strength
of a 0.018 difference would be reporting noise.

Two further limits, stated plainly:

- The validation curve was still rising at epoch 3 (0.2797, 0.4957, 0.5238), so more epochs would
  probably raise validation further. That would be a validation claim only, and it would widen the
  validation-to-test gap that is already 0.028 for the fine-tune against 0.017 for the baseline,
  which is the signature of fitting the validation set rather than learning more.
- With 1,120 training rows across three classes and two languages, this is a small-data fine-tune.
  It shows that the pipeline works end to end and that a multilingual model can be trained and
  evaluated on this data. It does not show that a transformer is the better choice here.

**Why there was no second run.** To show a better recipe beating the baseline on test, the test set
would have to be opened a second time. The test set was opened once, and a second look cannot be
undone once it is in the repository history. If a later run is done, the only number it can honestly
contribute is validation.

## Errors

`reports/errors_to_review_transformer.csv` holds all 121 test errors with a category, a confidence
and a flag for low confidence. They were tagged from the true and predicted labels, not by hand:

| Category | Count | What it means |
| --- | --- | --- |
| `polar_read_as_neutral` | 44 | a clearly negative or positive review called neutral |
| `neutral_read_as_polar` | 43 | a mixed or flat review called negative or positive |
| `polarity_flip` | 34 | negative read as positive, or the reverse |

90 of the 121 errors carry a confidence below 0.50, and the mean confidence across them is 0.4532,
so the model is not confidently wrong; it is unsure and wrong. The examples are genuinely hard
reviews, mixing praise and complaint in one paragraph, which is exactly where a three-class scheme
with a neutral middle is weakest.

## Where the code lives

`notebooks/ReviewPulse_Colab_FineTune.ipynb` is the run itself, with the Trainer block, the
training arguments, the per-epoch evaluation and the single test evaluation visible as code. The
baseline it is compared against is trained inside the same notebook on the same rows, so the
comparison is like for like rather than against a number from a different session.
