| Model | Role | Result type | Seeds | Pooled accuracy | Subject accuracy 95% CI | Pooled macro-F1 | Subject macro-F1 95% CI | Kappa | Macro OvR AUC | ECE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Flattened LR | generic baseline | single_model | 1 | 0.2731 | [0.2558, 0.2894] | 0.2730 | [0.2543, 0.2886] | 0.0309 | 0.5213 | 0.5584 |
| Flattened XGBoost | generic classifier ablation | single_model | 1 | 0.2982 | [0.2674, 0.3256] | 0.2980 | [0.2589, 0.3182] | 0.0643 | 0.5709 | 0.0510 |
| FBCSP + LDA | primary EEG-specific classical baseline | single_model | 1 | 0.4155 | [0.3310, 0.5023] | 0.4121 | [0.2480, 0.4527] | 0.2207 | 0.6510 | 0.0616 |
| FBCSP + LR | classifier ablation | single_model | 1 | 0.3989 | [0.3422, 0.4518] | 0.3914 | [0.3143, 0.4244] | 0.1986 | 0.6612 | 0.0359 |
| FBCSP + XGBoost | classifier ablation | single_model | 1 | 0.4232 | [0.3434, 0.5069] | 0.4190 | [0.3133, 0.4783] | 0.2310 | 0.6994 | 0.0255 |
| EEGNet repeated runs | primary deep model | repeated_run_mean | 5 | 0.5255 ± 0.0245 | [0.4064, 0.6502] | 0.5110 ± 0.0309 | [0.3566, 0.6269] | 0.3673 ± 0.0327 | 0.7864 ± 0.0154 | 0.0577 ± 0.0159 |
| EEGNet seed ensemble | secondary ensemble analysis | soft_voting_ensemble | 5 | 0.5424 | [0.4209, 0.6671] | 0.5288 | [0.3706, 0.6475] | 0.3899 | 0.8016 | 0.0844 |