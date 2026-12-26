# Negation experiment

The manual error review suggested marking the next two words after a negator. The rule covers a small English and Arabic list and stops at selected contrast words. Both models were fitted on the same training rows and evaluated on validation only.

| Model | Validation macro F1 | Accuracy |
| --- | --- | --- |
| Baseline | 0.5204 | 0.5208 |
| Negation marking | 0.5208 | 0.5208 |

Macro F1 difference: +0.0004, paired bootstrap 95% interval [-0.0312, 0.0315].

This is exploratory because the same validation errors informed the rule. The result does not establish an improvement on new data. The CV-selected baseline remains the selected model. No test rows were used in this experiment.

- ar (n=120): baseline 0.4745, negation 0.4919.
- en (n=120): baseline 0.5640, negation 0.5489.
