# Temporal CNN comparison

Network 1.0.0 on feature spec 1.0.0.

## Protocol

243744 bars of BTCUSDT 15m, from 2019-12-31T00:00:00Z to 2026-12-12T23:45:00Z.
Training, validation, and test are chronological. The purge drops 8 training windows and 8 validation windows whose forward labels reach the next block.
The search trains each candidate for at most 2 epochs on every 8 purged windows. The lowest validation loss is trained on every window as a classifier and as a return model. The classifier was trained again on the full training windows.

## Search

| candidate | sequence | receptive field | dropout | learning rate | validation loss | selected |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| baseline | 64 | 61 | 0.1 | 0.001 | 1.0982 |  |
| short_field | 32 | 29 | 0.1 | 0.001 | 1.0950 | yes |
| long_window | 96 | 61 | 0.1 | 0.001 | 1.0954 |  |
| wide_field | 128 | 125 | 0.1 | 0.001 | 1.0953 |  |
| no_dropout | 64 | 61 | 0 | 0.001 | 1.0990 |  |
| dropout_0.3 | 64 | 61 | 0.3 | 0.001 | 1.0973 |  |
| lr_3e-4 | 64 | 61 | 0.1 | 0.0003 | 1.1011 |  |
| lr_3e-3 | 64 | 61 | 0.1 | 0.003 | 1.0954 |  |

Selected `short_field`: sequence 32, dilations 1, 2, 4, receptive field 29, dropout 0.1, learning rate 0.001. Full-sample validation loss is 1.0953 for the classifier at epoch 5 and 0.7349 for the return head at epoch 2.

## Direction

Classification probabilities are temperature-scaled on the validation block. The return head is a Gaussian over the ATR-scaled forward return; its class probabilities integrate that Gaussian across the sideways band after the validation variance scale is applied. `class_frequency` repeats the training class shares. `train_mean` is a constant Gaussian at the training mean and standard deviation. `completed_return` predicts the last resolved return of the same horizon, with the training residual standard deviation.

### Horizon 1

Temperature 1.1781. Return variance scale 0.9733. Mean normalized entropy 0.9898. Mean confidence 0.3835. Mean predictive standard deviation 0.6946.

| model | rows | log loss | brier | balanced accuracy | ECE |
| --- | ---: | ---: | ---: | ---: | ---: |
| tcn_classification | 36482 | 1.0841 | 0.6553 | 0.3757 | 0.0576 |
| tcn_regression | 36482 | 0.9181 | 0.5367 | 0.3386 | 0.0945 |
| gaussian | 36482 | 0.9462 | 0.5493 | 0.3500 | 0.0467 |
| class_frequency | 36482 | 0.9095 | 0.5303 | 0.3333 | 0.0155 |
| train_mean | 36482 | 0.9354 | 0.5494 | 0.3333 | 0.1139 |
| completed_return | 36482 | 1.2616 | 0.7498 | 0.3309 | 0.3070 |

| model | MAE | RMSE | correlation | 80% coverage |
| --- | ---: | ---: | ---: | ---: |
| tcn_regression | 0.5031 | 0.7391 | 0.0010 | 0.8554 |
| train_mean | 0.5026 | 0.7388 |  |  |
| completed_return | 0.7427 | 1.0459 | -0.0023 |  |

Reliability of the calibrated classifier confidence:

| confidence bin | rows | accuracy | mean confidence |
| --- | ---: | ---: | ---: |
| 0.0–0.1 | 0 |  |  |
| 0.1–0.2 | 0 |  |  |
| 0.2–0.3 | 0 |  |  |
| 0.3–0.4 | 26958 | 0.4126 | 0.3678 |
| 0.4–0.5 | 9407 | 0.5216 | 0.4268 |
| 0.5–0.6 | 117 | 0.5128 | 0.5184 |
| 0.6–0.7 | 0 |  |  |
| 0.7–0.8 | 0 |  |  |
| 0.8–0.9 | 0 |  |  |
| 0.9–1.0 | 0 |  |  |

### Horizon 4

Temperature 1.9397. Return variance scale 1.0028. Mean normalized entropy 0.9969. Mean confidence 0.3624. Mean predictive standard deviation 1.4296.

| model | rows | log loss | brier | balanced accuracy | ECE |
| --- | ---: | ---: | ---: | ---: | ---: |
| tcn_classification | 36482 | 1.0945 | 0.6639 | 0.3687 | 0.0094 |
| tcn_regression | 36482 | 1.1097 | 0.6735 | 0.3384 | 0.0469 |
| gaussian | 36482 | 1.0958 | 0.6648 | 0.3546 | 0.0265 |
| class_frequency | 36482 | 1.0986 | 0.6667 | 0.3333 | 0.0288 |
| train_mean | 36482 | 1.1171 | 0.6782 | 0.3333 | 0.0521 |
| completed_return | 36482 | 1.3964 | 0.8211 | 0.3149 | 0.2785 |

| model | MAE | RMSE | correlation | 80% coverage |
| --- | ---: | ---: | ---: | ---: |
| tcn_regression | 1.0239 | 1.5308 | 0.0037 | 0.8588 |
| train_mean | 1.0232 | 1.5302 |  |  |
| completed_return | 1.5284 | 2.1577 | 0.0052 |  |

Reliability of the calibrated classifier confidence:

| confidence bin | rows | accuracy | mean confidence |
| --- | ---: | ---: | ---: |
| 0.0–0.1 | 0 |  |  |
| 0.1–0.2 | 0 |  |  |
| 0.2–0.3 | 0 |  |  |
| 0.3–0.4 | 35017 | 0.3687 | 0.3603 |
| 0.4–0.5 | 1465 | 0.3816 | 0.4122 |
| 0.5–0.6 | 0 |  |  |
| 0.6–0.7 | 0 |  |  |
| 0.7–0.8 | 0 |  |  |
| 0.8–0.9 | 0 |  |  |
| 0.9–1.0 | 0 |  |  |

### Horizon 8

Temperature 2.2867. Return variance scale 1.0233. Mean normalized entropy 0.9977. Mean confidence 0.3583. Mean predictive standard deviation 2.1191.

| model | rows | log loss | brier | balanced accuracy | ECE |
| --- | ---: | ---: | ---: | ---: | ---: |
| tcn_classification | 36482 | 1.0951 | 0.6643 | 0.3685 | 0.0080 |
| tcn_regression | 36482 | 1.1047 | 0.6681 | 0.3384 | 0.0449 |
| gaussian | 36482 | 1.0956 | 0.6645 | 0.3581 | 0.0272 |
| class_frequency | 36482 | 1.0902 | 0.6612 | 0.3333 | 0.0014 |
| train_mean | 36482 | 1.1067 | 0.6694 | 0.3333 | 0.0475 |
| completed_return | 36482 | 1.3737 | 0.7978 | 0.3125 | 0.2630 |

| model | MAE | RMSE | correlation | 80% coverage |
| --- | ---: | ---: | ---: | ---: |
| tcn_regression | 1.4818 | 2.2343 | 0.0136 | 0.8588 |
| train_mean | 1.4802 | 2.2347 |  |  |
| completed_return | 2.2358 | 3.1409 | 0.0108 |  |

Reliability of the calibrated classifier confidence:

| confidence bin | rows | accuracy | mean confidence |
| --- | ---: | ---: | ---: |
| 0.0–0.1 | 0 |  |  |
| 0.1–0.2 | 0 |  |  |
| 0.2–0.3 | 0 |  |  |
| 0.3–0.4 | 35810 | 0.3653 | 0.3574 |
| 0.4–0.5 | 672 | 0.4256 | 0.4106 |
| 0.5–0.6 | 0 |  |  |
| 0.6–0.7 | 0 |  |  |
| 0.7–0.8 | 0 |  |  |
| 0.8–0.9 | 0 |  |  |
| 0.9–1.0 | 0 |  |  |

## Regime

The regime is the filtered state at the decision bar. A regime needs at least 20 test windows to be listed.

| horizon | regime | rows | classification log loss | regression MAE | gaussian log loss |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | drift | 12585 | 1.0861 | 0.4920 | 0.9443 |
| 1 | quiet | 15090 | 1.0972 | 0.5307 | 0.9672 |
| 1 | selloff | 1995 | 1.0629 | 0.5167 | 0.9783 |
| 1 | uptrend | 6812 | 1.0576 | 0.4585 | 0.8939 |
| 4 | drift | 12585 | 1.0949 | 1.0117 | 1.0960 |
| 4 | quiet | 15090 | 1.0960 | 1.1092 | 1.0969 |
| 4 | selloff | 1995 | 1.0872 | 0.9060 | 1.0913 |
| 4 | uptrend | 6812 | 1.0925 | 0.8920 | 1.0945 |
| 8 | drift | 12585 | 1.0948 | 1.4506 | 1.0965 |
| 8 | quiet | 15090 | 1.0948 | 1.6478 | 1.0952 |
| 8 | selloff | 1995 | 1.0930 | 1.2642 | 1.0942 |
| 8 | uptrend | 6812 | 1.0972 | 1.2355 | 1.0952 |

