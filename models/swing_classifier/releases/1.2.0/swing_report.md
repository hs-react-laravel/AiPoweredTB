# Next swing classification

Swing classifier 1.2.0 on feature spec 1.0.0.
Experiment 1.2.0-G: Staged architecture integrated candidate.

## Label

The label is the HH, HL, LH, or LL relation of the next confirmed swing when that swing confirms within the coverage horizon. The horizon is the ceiling of the chosen quantile of confirmation distances whose swing confirms inside the training prefix. A fully observed horizon with no named swing is no swing. Rows whose horizon runs past the last bar are dropped. A training row is kept only when its label end is strictly before the next block.

The classes are HH, HL, LH, LL, and No swing. An exact equal pivot is not given a higher or lower name, so those rows are left out. The first pivot on a side has no relation yet and is left out when it falls inside the horizon.

## Sample

69120 bars of BTCUSDT 15m (last 720 calendar days), from 2024-12-23T00:00:00Z to 2026-12-12T23:45:00Z.
Each scale has its own classifier. Training rows whose label window reaches the next block are purged. The test block is scored once.

## micro

entry timing. The reversal threshold is 1 ATR. The coverage horizon is 7 bars (the training-prefix 0.8 quantile of confirmation distance).

| split | rows | first | last | HH | HL | LH | LL | No swing |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| fit | 11983 | 2024-12-28T05:00:00Z | 2026-02-25T01:15:00Z | 0.223 | 0.192 | 0.194 | 0.227 | 0.165 |
| validation | 2063 | 2026-02-25T02:00:00Z | 2026-05-10T22:00:00Z | 0.217 | 0.202 | 0.203 | 0.218 | 0.161 |
| calibration | 3037 | 2026-05-11T00:00:00Z | 2026-08-26T22:30:00Z | 0.218 | 0.193 | 0.200 | 0.229 | 0.160 |
| test | 3026 | 2026-08-27T00:00:00Z | 2026-12-12T23:00:00Z | 0.231 | 0.195 | 0.192 | 0.224 | 0.158 |

Purged rows: 1 at the validation cut, 1 at the calibration cut, 2 at the test cut. Class weights are inverse frequency on the fit block, capped at 15.

Training swing-to-swing counts. Rows are the previous named relation and columns are the next one.

| | HH | HL | LH | LL |
| --- | ---: | ---: | ---: | ---: |
| HH | 0 | 1725 | 0 | 771 |
| HL | 1710 | 0 | 1030 | 0 |
| LH | 0 | 1018 | 0 | 1749 |
| LL | 785 | 0 | 1738 | 0 |

### Calibration

Temperature 1.1518 was fit on the calibration block, with the legal-transition mask inside the loss. The table is the test block, scored once with that temperature.

| | log loss | brier | ECE |
| --- | ---: | ---: | ---: |
| raw | 0.7459 | 0.4342 | 0.0361 |
| temperature | 0.7448 | 0.4317 | 0.0105 |
| temperature and mask | 0.7342 | 0.4316 | 0.0153 |

### Test

Accuracy 0.6874, balanced accuracy 0.6571, macro F1 0.6085.
Log loss 0.7342 against the transition baseline 0.9830. Skill 0.2531.

| class | precision | recall | f1 | support |
| --- | ---: | ---: | ---: | ---: |
| HH | 0.7909 | 0.7693 | 0.7800 | 698 |
| HL | 0.6302 | 0.8407 | 0.7204 | 590 |
| LH | 0.6189 | 0.8569 | 0.7187 | 580 |
| LL | 0.7518 | 0.7894 | 0.7701 | 679 |
| No swing | 0.3182 | 0.0292 | 0.0535 | 479 |

Confusion matrix, rows are the label and columns are the prediction:

| | HH | HL | LH | LL | No swing |
| --- | ---: | ---: | ---: | ---: | ---: |
| HH | 537 | 0 | 151 | 0 | 10 |
| HL | 0 | 496 | 0 | 88 | 6 |
| LH | 74 | 0 | 497 | 0 | 9 |
| LL | 0 | 138 | 0 | 536 | 5 |
| No swing | 68 | 153 | 155 | 89 | 14 |

| model | log loss | brier | accuracy | balanced accuracy | macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| classifier | 0.7342 | 0.4316 | 0.6874 | 0.6571 | 0.6085 |
| transition baseline | 0.9830 | 0.5895 | 0.5430 | 0.5150 | 0.4704 |

Share of split gain:

| feature | gain share |
| --- | ---: |
| last_direction | 0.356 |
| distance_to_same_side_pivot | 0.226 |
| micro_last_direction | 0.044 |
| active_leg_vs_previous | 0.018 |
| volume_ratio_z | 0.017 |
| active_reversal_ratio | 0.014 |
| major_active_leg_age | 0.011 |
| swing_magnitude_trend | 0.010 |
| active_leg_velocity | 0.010 |
| major_confirmation_progress | 0.010 |
| spread_z | 0.009 |
| intermediate_leg_atr | 0.009 |

## intermediate

trade management. The reversal threshold is 2.5 ATR. The coverage horizon is 32 bars (the training-prefix 0.8 quantile of confirmation distance).

| split | rows | first | last | HH | HL | LH | LL | No swing |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| fit | 2761 | 2024-12-28T11:15:00Z | 2026-02-24T14:30:00Z | 0.221 | 0.182 | 0.180 | 0.216 | 0.202 |
| validation | 486 | 2026-02-25T05:00:00Z | 2026-05-10T20:00:00Z | 0.230 | 0.204 | 0.183 | 0.216 | 0.167 |
| calibration | 712 | 2026-05-11T00:15:00Z | 2026-08-26T14:45:00Z | 0.212 | 0.181 | 0.190 | 0.218 | 0.199 |
| test | 720 | 2026-08-27T01:15:00Z | 2026-12-12T21:30:00Z | 0.178 | 0.164 | 0.211 | 0.253 | 0.194 |

Purged rows: 2 at the validation cut, 1 at the calibration cut, 1 at the test cut. Class weights are inverse frequency on the fit block, capped at 15.

Training swing-to-swing counts. Rows are the previous named relation and columns are the next one.

| | HH | HL | LH | LL |
| --- | ---: | ---: | ---: | ---: |
| HH | 0 | 368 | 0 | 184 |
| HL | 380 | 0 | 226 | 0 |
| LH | 0 | 238 | 0 | 350 |
| LL | 172 | 0 | 362 | 0 |

### Calibration

Temperature 1.2598 was fit on the calibration block, with the legal-transition mask inside the loss. The table is the test block, scored once with that temperature.

| | log loss | brier | ECE |
| --- | ---: | ---: | ---: |
| raw | 0.7333 | 0.4257 | 0.0283 |
| temperature | 0.7571 | 0.4295 | 0.0652 |
| temperature and mask | 0.7268 | 0.4274 | 0.0480 |

### Test

Accuracy 0.6972, balanced accuracy 0.6951, macro F1 0.6334.
Log loss 0.7268 against the transition baseline 1.0071. Skill 0.2783.

| class | precision | recall | f1 | support |
| --- | ---: | ---: | ---: | ---: |
| HH | 0.7413 | 0.8281 | 0.7823 | 128 |
| HL | 0.6272 | 0.8983 | 0.7387 | 118 |
| LH | 0.6552 | 0.8750 | 0.7493 | 152 |
| LL | 0.7895 | 0.8242 | 0.8065 | 182 |
| No swing | 0.4667 | 0.0500 | 0.0903 | 140 |

Confusion matrix, rows are the label and columns are the prediction:

| | HH | HL | LH | LL | No swing |
| --- | ---: | ---: | ---: | ---: | ---: |
| HH | 106 | 0 | 22 | 0 | 0 |
| HL | 0 | 106 | 0 | 10 | 2 |
| LH | 13 | 0 | 133 | 0 | 6 |
| LL | 0 | 32 | 0 | 150 | 0 |
| No swing | 24 | 31 | 48 | 30 | 7 |

| model | log loss | brier | accuracy | balanced accuracy | macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| classifier | 0.7268 | 0.4274 | 0.6972 | 0.6951 | 0.6334 |
| transition baseline | 1.0071 | 0.6049 | 0.5250 | 0.5143 | 0.4582 |

Share of split gain:

| feature | gain share |
| --- | ---: |
| last_direction | 0.295 |
| intermediate_range_position | 0.215 |
| distance_to_same_side_pivot | 0.116 |
| intermediate_last_direction | 0.034 |
| resistance_dist | 0.020 |
| support_dist | 0.016 |
| active_leg_vs_previous | 0.014 |
| volume_ratio_z | 0.014 |
| active_leg_velocity | 0.012 |
| swing_magnitude_trend | 0.012 |
| distance_major_high_atr | 0.010 |
| distance_major_low_atr | 0.010 |

## major

major trend detection. The reversal threshold is 5 ATR. The coverage horizon is 136 bars (the training-prefix 0.8 quantile of confirmation distance).

| split | rows | first | last | HH | HL | LH | LL | No swing |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| fit | 695 | 2024-12-29T13:15:00Z | 2026-02-23T19:30:00Z | 0.230 | 0.187 | 0.174 | 0.216 | 0.193 |
| validation | 114 | 2026-02-25T14:45:00Z | 2026-05-10T20:30:00Z | 0.298 | 0.202 | 0.105 | 0.175 | 0.219 |
| calibration | 179 | 2026-05-11T03:00:00Z | 2026-08-25T09:45:00Z | 0.218 | 0.168 | 0.179 | 0.218 | 0.218 |
| test | 153 | 2026-08-27T08:00:00Z | 2026-12-11T14:30:00Z | 0.176 | 0.150 | 0.203 | 0.209 | 0.261 |

Purged rows: 1 at the validation cut, 2 at the calibration cut, 1 at the test cut. Class weights are inverse frequency on the fit block, capped at 15.

Training swing-to-swing counts. Rows are the previous named relation and columns are the next one.

| | HH | HL | LH | LL |
| --- | ---: | ---: | ---: | ---: |
| HH | 0 | 93 | 0 | 50 |
| HL | 94 | 0 | 55 | 0 |
| LH | 0 | 56 | 0 | 76 |
| LL | 49 | 0 | 77 | 0 |

### Calibration

Temperature 1.1263 was fit on the calibration block, with the legal-transition mask inside the loss. The table is the test block, scored once with that temperature.

| | log loss | brier | ECE |
| --- | ---: | ---: | ---: |
| raw | 1.0774 | 0.6245 | 0.1573 |
| temperature | 1.0570 | 0.6094 | 0.1065 |
| temperature and mask | 1.0098 | 0.6109 | 0.1402 |

### Test

Accuracy 0.5490, balanced accuracy 0.5952, macro F1 0.5185.
Log loss 1.0098 against the transition baseline 1.1123. Skill 0.0922.

| class | precision | recall | f1 | support |
| --- | ---: | ---: | ---: | ---: |
| HH | 0.5588 | 0.7037 | 0.6230 | 27 |
| HL | 0.4634 | 0.8261 | 0.5938 | 23 |
| LH | 0.6176 | 0.6774 | 0.6462 | 31 |
| LL | 0.5750 | 0.7188 | 0.6389 | 32 |
| No swing | 0.5000 | 0.0500 | 0.0909 | 40 |

Confusion matrix, rows are the label and columns are the prediction:

| | HH | HL | LH | LL | No swing |
| --- | ---: | ---: | ---: | ---: | ---: |
| HH | 19 | 0 | 8 | 0 | 0 |
| HL | 0 | 19 | 0 | 3 | 1 |
| LH | 9 | 0 | 21 | 0 | 1 |
| LL | 0 | 9 | 0 | 23 | 0 |
| No swing | 6 | 13 | 5 | 14 | 2 |

| model | log loss | brier | accuracy | balanced accuracy | macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| classifier | 1.0098 | 0.6109 | 0.5490 | 0.5952 | 0.5185 |
| transition baseline | 1.1123 | 0.6781 | 0.3791 | 0.4041 | 0.3437 |

Share of split gain:

| feature | gain share |
| --- | ---: |
| last_direction | 0.214 |
| distance_major_low_atr | 0.148 |
| distance_major_high_atr | 0.129 |
| major_range_position | 0.106 |
| distance_to_same_side_pivot | 0.074 |
| resistance_dist_z | 0.034 |
| major_last_direction | 0.026 |
| active_leg_vs_previous | 0.019 |
| macd_hist_z | 0.015 |
| rsi_z | 0.014 |
| structure_retracement | 0.013 |
| leg_atr_roll_z | 0.012 |

## Validation gate

Positive out-of-sample probability skill relative to the conditional swing-transition baseline. Skill is 1 minus the model log loss divided by the baseline log loss.

| scale | model log loss | baseline log loss | skill |
| --- | ---: | ---: | ---: |
| micro | 0.7342 | 0.9830 | 0.2531 |
| intermediate | 0.7268 | 1.0071 | 0.2783 |
| major | 1.0098 | 1.1123 | 0.0922 |

The gate passes.

## Example model output

intermediate at 2026-12-12T21:30:00Z. The last confirmed relation is HL.

| event | probability |
| --- | ---: |
| HH | 24% |
| HL | 0% |
| LH | 59% |
| LL | 0% |
| No swing | 17% |
