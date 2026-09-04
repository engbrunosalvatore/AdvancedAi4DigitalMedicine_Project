# MAMEM1 SSVEP exploratory signal analysis

## Dataset observation

- Local array shape: `(1081, 256, 1251)` (trials, channels, samples).
- Sampling frequency: `250.000 Hz`.
- Time support: `5.000 s` from the first to the last sample.
- Sample-count convention: `5.004 s`.
- Spectral EDA sample: `220` deterministically selected trials.

## Interpretation contract

- PSD and SNR summaries are descriptive signal analyses, not classification results.
- The stimulation frequency is the target label and is not supplied as an input feature.
- Channel indices are not interpreted anatomically because channel-name provenance is unavailable in the canonical NPZ.
- The command mapping is illustrative and has not been clinically validated.
- No statement of model superiority or clinical usability follows from these figures.

## Class-level descriptive summary

| true_label_id | true_label | true_frequency_hz | n_sampled_trials | n_subjects | mean_fundamental_snr_db | std_fundamental_snr_db | median_fundamental_snr_db | mean_harmonic_score_db | std_harmonic_score_db |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 6.66 | 6.6600 | 44 | 11 | 1.8400 | 3.4486 | 0.8185 | 0.1077 | 2.5844 |
| 1 | 7.5 | 7.5000 | 44 | 11 | -0.1484 | 3.4107 | 0.4253 | -0.5488 | 1.8647 |
| 2 | 8.57 | 8.5700 | 44 | 11 | -0.4063 | 2.9685 | -0.4268 | -0.8284 | 1.9405 |
| 3 | 10 | 10.0000 | 44 | 11 | -2.2181 | 3.7298 | -1.9148 | -1.7404 | 2.5684 |
| 4 | 12 | 12.0000 | 44 | 11 | -1.5524 | 3.7115 | -1.2608 | -1.5122 | 2.6109 |