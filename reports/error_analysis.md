# Validation error analysis

Hand-tagged 45 validation mistakes, including 22 Arabic and 23 English. The sample was selected by confidence within each language. It is not a random sample of all errors.

The model was fitted on training rows only. Confidence is the probability assigned to the predicted class. Tags are manual interpretations and may overlap in meaning. Each row has one primary tag.

Each CSV row includes the complete review, the source and the quoted evidence. The original label comes from the star rating. A tag describes a possible reason for the mismatch and does not establish that the label is wrong.

## Primary tags

| Type | Arabic | English | Total | Proposed fix |
| --- | --- | --- | --- | --- |
| mixed_sentiment | 10 | 13 | 23 | Test contrast-aware features around but and لكن. |
| short_context | 4 | 4 | 8 | Test character features and collect more short reviews. |
| narrative_or_quote | 7 | 0 | 7 | Distinguish quoted or story content from the reviewer's judgment. |
| negation | 1 | 4 | 5 | Test marking words near English and Arabic negators. |
| implicit_complaint | 0 | 2 | 2 | Test features for consequences and repair language. |

## Examples

- en, neutral → positive (0.730): “Good price. We'll see” Positive price cue with an uncertain outcome.
- ar, positive → neutral (0.688): “و رغم ان طريقه الكتابه مختلفة” Praise is followed by a qualification about style.
- en, positive → negative (0.620): “It does not pull or tug” Negated negative verbs describe a benefit.
- ar, neutral → negative (0.581): “مش سهلة ومحتاجة امعان” Difficulty is negated before praise for deeper meaning.
- ar, positive → neutral (0.532): “لا أعرف إن كانت كذلك” The review discusses whether the story is true and describes immersion.
- ar, negative → neutral (0.517): “ولكن ربما قد نجد تلك الفئه” Plot comparison and uncertainty dominate the wording.
- en, negative → positive (0.523): “Very difficult to clean” A short complaint contains little context for separating neutral from negative.
- en, neutral → negative (0.517): “These did not stay up all day” A brief fit complaint requires interpreting the whole sentence.
- en, neutral → negative (0.496): “I don't use it anymore” The complaint is expressed through consequences.
- en, neutral → negative (0.482): “Carb did come damaged/bent” Technical terms and repair details obscure the complaint.

## Experiment

The negation-marking experiment and its validation results are in `reports/negation_experiment.md`. The validation set informed the proposal, so the result is exploratory. The test set is not used for this experiment.
