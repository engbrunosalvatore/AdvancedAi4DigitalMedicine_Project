| Model | Role | Result type | Seeds | Pooled accuracy | Subject accuracy 95% CI | Pooled macro-F1 | Subject macro-F1 95% CI | Kappa | Macro OvR AUC | ECE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Flattened LR | generic baseline | single_model | 1 | 0.2795 | [0.2683, 0.2919] | 0.2793 | [0.2680, 0.2907] | 0.0394 | 0.5235 | 0.5582 |
| FBCSP + LDA | primary EEG-specific classical baseline | single_model | 1 | 0.3372 | [0.2913, 0.3945] | 0.3170 | [0.2030, 0.3345] | 0.1163 | 0.5914 | 0.1505 |
| EEGNet repeated runs | primary deep model | repeated_run_mean | 5 | 0.4277 ± 0.0113 | [0.3331, 0.5244] | 0.4187 ± 0.0091 | [0.2703, 0.4925] | 0.2369 ± 0.0151 | 0.6835 ± 0.0173 | 0.0781 ± 0.0155 |