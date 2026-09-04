| Model | Role | Result type | Seeds | Pooled accuracy | Subject accuracy 95% CI | Pooled macro-F1 | Subject macro-F1 95% CI | Kappa | Macro OvR AUC | ECE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Flattened LR | generic baseline | single_model | 1 | 0.2731 | [0.2558, 0.2894] | 0.2730 | [0.2543, 0.2886] | 0.0309 | 0.5213 | 0.5584 |
| FBCSP + LDA | primary EEG-specific classical baseline | single_model | 1 | 0.4155 | [0.3310, 0.5023] | 0.4121 | [0.2480, 0.4527] | 0.2207 | 0.6510 | 0.0616 |
| EEGNet repeated runs | primary deep model | repeated_run_mean | 5 | 0.5255 ± 0.0245 | [0.4064, 0.6502] | 0.5110 ± 0.0309 | [0.3566, 0.6269] | 0.3673 ± 0.0327 | 0.7864 ± 0.0154 | 0.0577 ± 0.0159 |