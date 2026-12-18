# Next swing classification

Swing classifier 1.2.0 on feature spec 1.0.0.
Experiment 1.2.0-C: Staged architecture with shorter coverage horizon.

## Label

The label is the HH, HL, LH, or LL relation of the next confirmed swing when that swing confirms within the coverage horizon. The horizon is the ceiling of the chosen quantile of confirmation distances whose swing confirms inside the training prefix. A fully observed horizon with no named swing is no swing. Rows whose horizon runs past the last bar are dropped. A training row is kept only when its label end is strictly before the next block.

The classes are HH, HL, LH, LL, and No swing. An exact equal pivot is not given a higher or lower name, so those rows are left out. The first pivot on a side has no relation yet and is left out when it falls inside the horizon.

## Sample

69120 bars of BTCUSDT 15m (last 720 calendar days), from 2024-12-23T00:00:00Z to 2026-12-12T23:45:00Z.
Each scale has its own classifier. Training rows whose label window reaches the next block are purged. The test block is scored once.

## micro

entry timing. The reversal threshold is 1 ATR. The coverage horizon is 6 bars (the training-prefix 0.75 quantile of confirmation distance).

| split | rows | first | last | HH | HL | LH | LL | No swing |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| fit | 12569 | 2024-12-28T04:45:00Z | 2026-02-25T01:15:00Z | 0.208 | 0.183 | 0.185 | 0.213 | 0.211 |
| validation | 2191 | 2026-02-25T02:00:00Z | 2026-05-10T22:00:00Z | 0.204 | 0.190 | 0.191 | 0.203 | 0.211 |
| calibration | 3204 | 2026-05-11T00:00:00Z | 2026-08-26T22:30:00Z | 0.203 | 0.183 | 0.189 | 0.214 | 0.211 |
| test | 3189 | 2026-08-27T00:00:00Z | 2026-12-12T23:00:00Z | 0.214 | 0.185 | 0.182 | 0.209 | 0.210 |

Purged rows: 1 at the validation cut, 1 at the calibration cut, 2 at the test cut. Class weights are inverse frequency on the fit block, capped at 10.

Training swing-to-swing counts. Rows are the previous named relation and columns are the next one.

| | HH | HL | LH | LL |
| --- | ---: | ---: | ---: | ---: |
| HH | 0 | 1725 | 0 | 771 |
| HL | 1710 | 0 | 1030 | 0 |
| LH | 0 | 1018 | 0 | 1749 |
| LL | 785 | 0 | 1738 | 0 |

### Calibration

Temperature 1.1869 was fit on the calibration block, with the legal-transition mask inside the loss. The table is the test block, scored once with that temperature.

| | log loss | brier | ECE |
| --- | ---: | ---: | ---: |
| raw | 0.7899 | 0.4678 | 0.0554 |
| temperature | 0.7875 | 0.4623 | 0.0173 |
| temperature and mask | 0.7729 | 0.4623 | 0.0217 |

### Test

Accuracy 0.6532, balanced accuracy 0.6636, macro F1 0.5953.
Log loss 0.7729 against the transition baseline 1.0257. Skill 0.2465.

| class | precision | recall | f1 | support |
| --- | ---: | ---: | ---: | ---: |
| HH | 0.7626 | 0.7760 | 0.7692 | 683 |
| HL | 0.5917 | 0.8424 | 0.6951 | 590 |
| LH | 0.5895 | 0.8741 | 0.7042 | 580 |
| LL | 0.7224 | 0.7985 | 0.7586 | 665 |
| No swing | 0.3051 | 0.0268 | 0.0493 | 671 |

Confusion matrix, rows are the label and columns are the prediction:

| | HH | HL | LH | LL | No swing |
| --- | ---: | ---: | ---: | ---: | ---: |
| HH | 530 | 0 | 138 | 0 | 15 |
| HL | 0 | 497 | 0 | 87 | 6 |
| LH | 58 | 0 | 507 | 0 | 15 |
| LL | 0 | 129 | 0 | 531 | 5 |
| No swing | 107 | 214 | 215 | 117 | 18 |

| model | log loss | brier | accuracy | balanced accuracy | macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| classifier | 0.7729 | 0.4623 | 0.6532 | 0.6636 | 0.5953 |
| transition baseline | 1.0257 | 0.6158 | 0.5111 | 0.5169 | 0.4559 |

Share of split gain:

| feature | gain share |
| --- | ---: |
| last_direction | 0.367 |
| distance_to_same_side_pivot | 0.241 |
| micro_last_direction | 0.045 |
| active_leg_vs_previous | 0.016 |
| volume_ratio_z | 0.016 |
| active_reversal_ratio | 0.016 |
| resistance_dist | 0.009 |
| major_active_leg_age | 0.009 |
| same_side_breakout | 0.009 |
| support_dist | 0.009 |
| major_confirmation_progress | 0.008 |
| active_leg_velocity | 0.008 |

## intermediate

trade management. The reversal threshold is 2.5 ATR. The coverage horizon is 28 bars (the training-prefix 0.75 quantile of confirmation distance).

| split | rows | first | last | HH | HL | LH | LL | No swing |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| fit | 2882 | 2024-12-28T10:15:00Z | 2026-02-24T14:30:00Z | 0.207 | 0.174 | 0.172 | 0.200 | 0.247 |
| validation | 519 | 2026-02-25T05:00:00Z | 2026-05-10T20:00:00Z | 0.214 | 0.191 | 0.171 | 0.195 | 0.229 |
| calibration | 745 | 2026-05-11T00:15:00Z | 2026-08-26T14:45:00Z | 0.201 | 0.173 | 0.181 | 0.205 | 0.239 |
| test | 753 | 2026-08-27T00:15:00Z | 2026-12-12T21:30:00Z | 0.162 | 0.157 | 0.202 | 0.238 | 0.242 |

Purged rows: 2 at the validation cut, 1 at the calibration cut, 1 at the test cut. Class weights are inverse frequency on the fit block, capped at 10.

Training swing-to-swing counts. Rows are the previous named relation and columns are the next one.

| | HH | HL | LH | LL |
| --- | ---: | ---: | ---: | ---: |
| HH | 0 | 368 | 0 | 184 |
| HL | 380 | 0 | 226 | 0 |
| LH | 0 | 238 | 0 | 350 |
| LL | 172 | 0 | 362 | 0 |

### Calibration

Temperature 1.3978 was fit on the calibration block, with the legal-transition mask inside the loss. The table is the test block, scored once with that temperature.

| | log loss | brier | ECE |
| --- | ---: | ---: | ---: |
| raw | 0.7830 | 0.4641 | 0.0467 |
| temperature | 0.8025 | 0.4621 | 0.0439 |
| temperature and mask | 0.7707 | 0.4602 | 0.0263 |

### Test

Accuracy 0.6574, balanced accuracy 0.6919, macro F1 0.6109.
Log loss 0.7707 against the transition baseline 1.0385. Skill 0.2579.

| class | precision | recall | f1 | support |
| --- | ---: | ---: | ---: | ---: |
| HH | 0.6442 | 0.8607 | 0.7368 | 122 |
| HL | 0.5930 | 0.8644 | 0.7034 | 118 |
| LH | 0.6447 | 0.8355 | 0.7278 | 152 |
| LL | 0.7650 | 0.8547 | 0.8074 | 179 |
| No swing | 0.3810 | 0.0440 | 0.0788 | 182 |

Confusion matrix, rows are the label and columns are the prediction:

| | HH | HL | LH | LL | No swing |
| --- | ---: | ---: | ---: | ---: | ---: |
| HH | 105 | 0 | 16 | 0 | 1 |
| HL | 0 | 102 | 0 | 14 | 2 |
| LH | 16 | 0 | 127 | 0 | 9 |
| LL | 0 | 25 | 0 | 153 | 1 |
| No swing | 42 | 45 | 54 | 33 | 8 |

| model | log loss | brier | accuracy | balanced accuracy | macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| classifier | 0.7707 | 0.4602 | 0.6574 | 0.6919 | 0.6109 |
| transition baseline | 1.0385 | 0.6253 | 0.4940 | 0.5145 | 0.4426 |

Share of split gain:

| feature | gain share |
| --- | ---: |
| last_direction | 0.275 |
| intermediate_range_position | 0.250 |
| distance_to_same_side_pivot | 0.104 |
| intermediate_last_direction | 0.027 |
| resistance_dist | 0.018 |
| support_dist | 0.018 |
| volume_ratio_z | 0.013 |
| active_leg_vs_previous | 0.012 |
| swing_magnitude_trend | 0.012 |
| micro_leg_atr | 0.011 |
| active_leg_velocity | 0.010 |
| distance_major_low_atr | 0.010 |

## major

major trend detection. The reversal threshold is 5 ATR. The coverage horizon is 116 bars (the training-prefix 0.75 quantile of confirmation distance).

| split | rows | first | last | HH | HL | LH | LL | No swing |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| fit | 726 | 2024-12-29T08:15:00Z | 2026-02-23T19:30:00Z | 0.213 | 0.178 | 0.167 | 0.201 | 0.241 |
| validation | 121 | 2026-02-25T14:45:00Z | 2026-05-10T20:30:00Z | 0.273 | 0.190 | 0.099 | 0.157 | 0.281 |
| calibration | 186 | 2026-05-11T03:00:00Z | 2026-08-25T09:45:00Z | 0.210 | 0.161 | 0.172 | 0.210 | 0.247 |
| test | 160 | 2026-08-27T08:00:00Z | 2026-12-11T17:45:00Z | 0.156 | 0.144 | 0.194 | 0.200 | 0.306 |

Purged rows: 1 at the validation cut, 2 at the calibration cut, 1 at the test cut. Class weights are inverse frequency on the fit block, capped at 10.

Training swing-to-swing counts. Rows are the previous named relation and columns are the next one.

| | HH | HL | LH | LL |
| --- | ---: | ---: | ---: | ---: |
| HH | 0 | 93 | 0 | 50 |
| HL | 94 | 0 | 55 | 0 |
| LH | 0 | 56 | 0 | 76 |
| LL | 49 | 0 | 77 | 0 |

### Calibration

Temperature 1.1693 was fit on the calibration block, with the legal-transition mask inside the loss. The table is the test block, scored once with that temperature.

| | log loss | brier | ECE |
| --- | ---: | ---: | ---: |
| raw | 1.0812 | 0.6225 | 0.1403 |
| temperature | 1.0637 | 0.6041 | 0.0954 |
| temperature and mask | 0.9980 | 0.6067 | 0.1209 |

### Test

Accuracy 0.5500, balanced accuracy 0.6281, macro F1 0.5345.
Log loss 0.9980 against the transition baseline 1.1223. Skill 0.1107.

| class | precision | recall | f1 | support |
| --- | ---: | ---: | ---: | ---: |
| HH | 0.5588 | 0.7600 | 0.6441 | 25 |
| HL | 0.4318 | 0.8261 | 0.5672 | 23 |
| LH | 0.6154 | 0.7742 | 0.6857 | 31 |
| LL | 0.6216 | 0.7188 | 0.6667 | 32 |
| No swing | 0.5000 | 0.0612 | 0.1091 | 49 |

Confusion matrix, rows are the label and columns are the prediction:

| | HH | HL | LH | LL | No swing |
| --- | ---: | ---: | ---: | ---: | ---: |
| HH | 19 | 0 | 6 | 0 | 0 |
| HL | 0 | 19 | 0 | 3 | 1 |
| LH | 7 | 0 | 24 | 0 | 0 |
| LL | 0 | 7 | 0 | 23 | 2 |
| No swing | 8 | 18 | 9 | 11 | 3 |

| model | log loss | brier | accuracy | balanced accuracy | macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| classifier | 0.9980 | 0.6067 | 0.5500 | 0.6281 | 0.5345 |
| transition baseline | 1.1223 | 0.6830 | 0.3563 | 0.4032 | 0.3308 |

Share of split gain:

| feature | gain share |
| --- | ---: |
| last_direction | 0.221 |
| distance_major_high_atr | 0.159 |
| distance_major_low_atr | 0.145 |
| major_range_position | 0.126 |
| distance_to_same_side_pivot | 0.088 |
| major_last_direction | 0.033 |
| active_leg_vs_previous | 0.026 |
| resistance_dist_z | 0.023 |
| ema_dist_z | 0.013 |
| intermediate_range_position | 0.011 |
| micro_leg_atr | 0.010 |
| swing_relation_lag_4 | 0.010 |

## Validation gate

Positive out-of-sample probability skill relative to the conditional swing-transition baseline. Skill is 1 minus the model log loss divided by the baseline log loss.

| scale | model log loss | baseline log loss | skill |
| --- | ---: | ---: | ---: |
| micro | 0.7729 | 1.0257 | 0.2465 |
| intermediate | 0.7707 | 1.0385 | 0.2579 |
| major | 0.9980 | 1.1223 | 0.1107 |

The gate passes.

## Example model output

intermediate at 2026-12-12T21:30:00Z. The last confirmed relation is HL.

| event | probability |
| --- | ---: |
| HH | 23% |
| HL | 0% |
| LH | 63% |
| LL | 0% |
| No swing | 15% |
