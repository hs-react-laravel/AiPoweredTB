# Next swing classification

Swing classifier 1.1.0 on feature spec 1.0.0.

## Label

The label is the HH, HL, LH, or LL relation of the next confirmed swing when that swing confirms within the coverage horizon. The horizon is the ceiling of the chosen quantile of confirmation distances whose swing confirms inside the training prefix. A fully observed horizon with no named swing is no swing. Rows whose horizon runs past the last bar are dropped. A training row is kept only when its label end is strictly before the next block.

The classes are HH, HL, LH, LL, and No swing. An exact equal pivot is not given a higher or lower name, so those rows are left out. The first pivot on a side has no relation yet and is left out when it falls inside the horizon.

## Sample

8640 bars of BTCUSDT 15m (last 90 calendar days), from 2026-09-14T00:00:00Z to 2026-12-12T23:45:00Z.
Each scale has its own classifier. Training rows whose label window reaches the next block are purged. The test block is scored once.

## micro

entry timing. The reversal threshold is 1 ATR. The coverage horizon is 10 bars (the training-prefix 0.9 quantile of confirmation distance).

| split | rows | first | last | HH | HL | LH | LL | No swing |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| fit | 1299 | 2026-09-19T05:45:00Z | 2026-11-07T03:45:00Z | 0.268 | 0.213 | 0.204 | 0.241 | 0.074 |
| validation | 231 | 2026-11-07T08:00:00Z | 2026-11-15T23:00:00Z | 0.208 | 0.182 | 0.251 | 0.299 | 0.061 |
| calibration | 339 | 2026-11-16T00:00:00Z | 2026-11-29T10:15:00Z | 0.212 | 0.212 | 0.227 | 0.257 | 0.091 |
| test | 329 | 2026-11-29T12:15:00Z | 2026-12-12T23:00:00Z | 0.255 | 0.210 | 0.179 | 0.261 | 0.094 |

Purged rows: 1 at the validation cut, 1 at the calibration cut, 2 at the test cut. Class weights are inverse frequency on the fit block, capped at 10.

Training swing-to-swing counts. Rows are the previous named relation and columns are the next one.

| | HH | HL | LH | LL |
| --- | ---: | ---: | ---: | ---: |
| HH | 0 | 221 | 0 | 102 |
| HL | 217 | 0 | 132 | 0 |
| LH | 0 | 127 | 0 | 218 |
| LL | 106 | 0 | 213 | 0 |

### Calibration

Temperature 1.1518 was fit on the calibration block, with the legal-transition mask inside the loss. The table is the test block, scored once with that temperature.

| | log loss | brier | ECE |
| --- | ---: | ---: | ---: |
| raw | 0.7912 | 0.4403 | 0.0496 |
| temperature | 0.7990 | 0.4425 | 0.0503 |
| temperature and mask | 0.7727 | 0.4413 | 0.0391 |

### Test

Accuracy 0.6869, balanced accuracy 0.6360, macro F1 0.6301.
Log loss 0.7727 against the transition baseline 0.8582. Skill 0.0996.

| class | precision | recall | f1 | support |
| --- | ---: | ---: | ---: | ---: |
| HH | 0.8382 | 0.6786 | 0.7500 | 84 |
| HL | 0.6667 | 0.6377 | 0.6519 | 69 |
| LH | 0.6667 | 0.8475 | 0.7463 | 59 |
| LL | 0.7556 | 0.7907 | 0.7727 | 86 |
| No swing | 0.2333 | 0.2258 | 0.2295 | 31 |

Confusion matrix, rows are the label and columns are the prediction:

| | HH | HL | LH | LL | No swing |
| --- | ---: | ---: | ---: | ---: | ---: |
| HH | 57 | 0 | 18 | 0 | 9 |
| HL | 0 | 44 | 0 | 18 | 7 |
| LH | 7 | 0 | 50 | 0 | 2 |
| LL | 0 | 13 | 0 | 68 | 5 |
| No swing | 4 | 9 | 7 | 4 | 7 |

| model | log loss | brier | accuracy | balanced accuracy | macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| classifier | 0.7727 | 0.4413 | 0.6869 | 0.6360 | 0.6301 |
| transition baseline | 0.8582 | 0.5078 | 0.6474 | 0.5733 | 0.5431 |

Share of split gain:

| feature | gain share |
| --- | ---: |
| last_direction | 0.357 |
| leg_atr | 0.084 |
| leg_atr_roll_z | 0.062 |
| resistance_dist | 0.060 |
| support_dist | 0.038 |
| volume_ratio_z | 0.038 |
| resistance_dist_z | 0.036 |
| ema_dist_z | 0.029 |
| macd_hist_z | 0.022 |
| p_bull_trending | 0.022 |
| p_low_volatility_range | 0.021 |
| support_dist_z | 0.020 |

## intermediate

trade management. The reversal threshold is 2.5 ATR. The coverage horizon is 49 bars (the training-prefix 0.9 quantile of confirmation distance).

| split | rows | first | last | HH | HL | LH | LL | No swing |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| fit | 315 | 2026-09-19T09:00:00Z | 2026-11-06T15:00:00Z | 0.232 | 0.190 | 0.210 | 0.279 | 0.089 |
| validation | 54 | 2026-11-07T09:15:00Z | 2026-11-15T14:15:00Z | 0.167 | 0.222 | 0.315 | 0.259 | 0.037 |
| calibration | 76 | 2026-11-16T00:30:00Z | 2026-11-29T10:30:00Z | 0.158 | 0.145 | 0.276 | 0.329 | 0.092 |
| test | 75 | 2026-11-29T20:00:00Z | 2026-12-12T21:30:00Z | 0.120 | 0.173 | 0.280 | 0.347 | 0.080 |

Purged rows: 1 at the validation cut, 1 at the calibration cut, 2 at the test cut. Class weights are inverse frequency on the fit block, capped at 10.

Training swing-to-swing counts. Rows are the previous named relation and columns are the next one.

| | HH | HL | LH | LL |
| --- | ---: | ---: | ---: | ---: |
| HH | 0 | 41 | 0 | 25 |
| HL | 48 | 0 | 28 | 0 |
| LH | 0 | 35 | 0 | 52 |
| LL | 18 | 0 | 59 | 0 |

### Calibration

Temperature 1.0379 was fit on the calibration block, with the legal-transition mask inside the loss. The table is the test block, scored once with that temperature.

| | log loss | brier | ECE |
| --- | ---: | ---: | ---: |
| raw | 0.6817 | 0.3594 | 0.1312 |
| temperature | 0.6925 | 0.3633 | 0.1525 |
| temperature and mask | 0.6029 | 0.3452 | 0.0902 |

### Test

Accuracy 0.7467, balanced accuracy 0.6281, macro F1 0.6392.
Log loss 0.6029 against the transition baseline 0.8188. Skill 0.2637.

| class | precision | recall | f1 | support |
| --- | ---: | ---: | ---: | ---: |
| HH | 1.0000 | 0.4444 | 0.6154 | 9 |
| HL | 0.7143 | 0.7692 | 0.7407 | 13 |
| LH | 0.7407 | 0.9524 | 0.8333 | 21 |
| LL | 0.8750 | 0.8077 | 0.8400 | 26 |
| No swing | 0.1667 | 0.1667 | 0.1667 | 6 |

Confusion matrix, rows are the label and columns are the prediction:

| | HH | HL | LH | LL | No swing |
| --- | ---: | ---: | ---: | ---: | ---: |
| HH | 4 | 0 | 3 | 0 | 2 |
| HL | 0 | 10 | 0 | 2 | 1 |
| LH | 0 | 0 | 20 | 0 | 1 |
| LL | 0 | 4 | 0 | 21 | 1 |
| No swing | 0 | 0 | 4 | 1 | 1 |

| model | log loss | brier | accuracy | balanced accuracy | macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| classifier | 0.6029 | 0.3452 | 0.7467 | 0.6281 | 0.6392 |
| transition baseline | 0.8188 | 0.4885 | 0.6800 | 0.5717 | 0.5377 |

Share of split gain:

| feature | gain share |
| --- | ---: |
| last_direction | 0.233 |
| leg_atr | 0.104 |
| rsi_z | 0.080 |
| retracement_x_leg | 0.071 |
| ema_dist_z | 0.066 |
| dstack | 0.063 |
| support_dist | 0.043 |
| resistance_dist | 0.038 |
| resistance_dist_z | 0.030 |
| p_low_volatility_range | 0.027 |
| support_dist_z | 0.025 |
| volume_ratio_z | 0.022 |

## major

major trend detection. The reversal threshold is 5 ATR. The coverage horizon is 170 bars (the training-prefix 0.9 quantile of confirmation distance).

| split | rows | first | last | HH | HL | LH | LL | No swing |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| fit | 72 | 2026-09-19T20:45:00Z | 2026-11-04T07:00:00Z | 0.236 | 0.194 | 0.222 | 0.236 | 0.111 |
| validation | 9 | 2026-11-07T09:00:00Z | 2026-11-14T02:15:00Z | 0.000 | 0.111 | 0.333 | 0.444 | 0.111 |
| calibration | 12 | 2026-11-16T21:30:00Z | 2026-11-27T14:30:00Z | 0.167 | 0.167 | 0.250 | 0.083 | 0.333 |
| test | 15 | 2026-11-29T13:15:00Z | 2026-12-11T14:30:00Z | 0.200 | 0.133 | 0.200 | 0.267 | 0.200 |

Purged rows: 1 at the validation cut, 1 at the calibration cut, 1 at the test cut. Class weights are inverse frequency on the fit block, capped at 10.

Training swing-to-swing counts. Rows are the previous named relation and columns are the next one.

| | HH | HL | LH | LL |
| --- | ---: | ---: | ---: | ---: |
| HH | 0 | 7 | 0 | 5 |
| HL | 7 | 0 | 8 | 0 |
| LH | 0 | 8 | 0 | 12 |
| LL | 5 | 0 | 12 | 0 |

### Calibration

Temperature 9.9250 was fit on the calibration block, with the legal-transition mask inside the loss. The table is the test block, scored once with that temperature.

| | log loss | brier | ECE |
| --- | ---: | ---: | ---: |
| raw | 1.6094 | 0.8000 | 0.0667 |
| temperature | 1.6094 | 0.8000 | 0.0667 |
| temperature and mask | 1.0986 | 0.6667 | 0.0000 |

### Test

Accuracy 0.3333, balanced accuracy 0.4000, macro F1 0.2000.
Log loss 1.0986 against the transition baseline 1.1609. Skill 0.0537.

| class | precision | recall | f1 | support |
| --- | ---: | ---: | ---: | ---: |
| HH | 0.4286 | 1.0000 | 0.6000 | 3 |
| HL | 0.2500 | 1.0000 | 0.4000 | 2 |
| LH |  | 0.0000 |  | 3 |
| LL |  | 0.0000 |  | 4 |
| No swing |  | 0.0000 |  | 3 |

Confusion matrix, rows are the label and columns are the prediction:

| | HH | HL | LH | LL | No swing |
| --- | ---: | ---: | ---: | ---: | ---: |
| HH | 3 | 0 | 0 | 0 | 0 |
| HL | 0 | 2 | 0 | 0 | 0 |
| LH | 3 | 0 | 0 | 0 | 0 |
| LL | 0 | 4 | 0 | 0 | 0 |
| No swing | 1 | 2 | 0 | 0 | 0 |

| model | log loss | brier | accuracy | balanced accuracy | macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| classifier | 1.0986 | 0.6667 | 0.3333 | 0.4000 | 0.2000 |
| transition baseline | 1.1609 | 0.6894 | 0.2000 | 0.1833 | 0.1810 |

Share of split gain:

| feature | gain share |
| --- | ---: |

## Validation gate

Positive out-of-sample probability skill relative to the conditional swing-transition baseline. Skill is 1 minus the model log loss divided by the baseline log loss.

| scale | model log loss | baseline log loss | skill |
| --- | ---: | ---: | ---: |
| micro | 0.7727 | 0.8582 | 0.0996 |
| intermediate | 0.6029 | 0.8188 | 0.2637 |
| major | 1.0986 | 1.1609 | 0.0537 |

The gate passes.

## Example model output

intermediate at 2026-12-12T21:30:00Z. The last confirmed relation is HL.

| event | probability |
| --- | ---: |
| HH | 38% |
| HL | 0% |
| LH | 42% |
| LL | 0% |
| No swing | 20% |
