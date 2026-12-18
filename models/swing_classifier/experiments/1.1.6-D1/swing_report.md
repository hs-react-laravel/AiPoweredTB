# Next swing classification

Swing classifier 1.2.0 on feature spec 1.0.0.
Experiment 1.1.6-D1: Verify AUC calculation and class prevalence reporting.

## Label

The label is the HH, HL, LH, or LL relation of the next confirmed swing when that swing confirms within the coverage horizon. The horizon is the ceiling of the chosen quantile of confirmation distances whose swing confirms inside the training prefix. A fully observed horizon with no named swing is no swing. Rows whose horizon runs past the last bar are dropped. A training row is kept only when its label end is strictly before the next block.

The classes are HH, HL, LH, LL, and No swing. An exact equal pivot is not given a higher or lower name, so those rows are left out. The first pivot on a side has no relation yet and is left out when it falls inside the horizon.

## Sample

69120 bars of BTCUSDT 15m (last 720 calendar days), from 2024-12-23T00:00:00Z to 2026-12-12T23:45:00Z.
Each scale has its own classifier. Training rows whose label window reaches the next block are purged. The test block is scored once.

## micro

entry timing. The reversal threshold is 1 ATR. The coverage horizon is 9 bars (the training-prefix 0.9 quantile of confirmation distance).

| split | rows | first | last | HH | HL | LH | LL | No swing |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| fit | 11297 | 2024-12-28T05:30:00Z | 2026-02-25T01:00:00Z | 0.243 | 0.204 | 0.206 | 0.247 | 0.101 |
| validation | 1925 | 2026-02-25T01:30:00Z | 2026-05-10T21:00:00Z | 0.241 | 0.217 | 0.217 | 0.242 | 0.084 |
| calibration | 2842 | 2026-05-11T00:00:00Z | 2026-08-26T22:30:00Z | 0.241 | 0.207 | 0.214 | 0.252 | 0.086 |
| test | 2842 | 2026-08-27T00:00:00Z | 2026-12-12T23:00:00Z | 0.252 | 0.208 | 0.204 | 0.243 | 0.093 |

Purged rows: 1 at the validation cut, 1 at the calibration cut, 2 at the test cut. Class weights are inverse frequency on the fit block, capped at 10.

Training swing-to-swing counts. Rows are the previous named relation and columns are the next one.

| | HH | HL | LH | LL |
| --- | ---: | ---: | ---: | ---: |
| HH | 0 | 1725 | 0 | 771 |
| HL | 1710 | 0 | 1030 | 0 |
| LH | 0 | 1018 | 0 | 1749 |
| LL | 785 | 0 | 1738 | 0 |

### Calibration

Temperature 1.1017 was fit on the calibration block, with the legal-transition mask inside the loss. The table is the test block, scored once with that temperature.

| | log loss | brier | ECE |
| --- | ---: | ---: | ---: |
| raw | 0.6661 | 0.3807 | 0.0229 |
| temperature | 0.6643 | 0.3797 | 0.0195 |
| temperature and mask | 0.6594 | 0.3796 | 0.0196 |

### Test

Accuracy 0.7308, balanced accuracy 0.6485, macro F1 0.6204.
Log loss 0.6594 against the transition baseline 0.8989. Skill 0.2664.

| class | precision | recall | f1 | support |
| --- | ---: | ---: | ---: | ---: |
| HH | 0.8220 | 0.7727 | 0.7965 | 717 |
| HL | 0.6740 | 0.8271 | 0.7428 | 590 |
| LH | 0.6722 | 0.8448 | 0.7487 | 580 |
| LL | 0.7909 | 0.7829 | 0.7869 | 691 |
| No swing | 0.1290 | 0.0152 | 0.0271 | 264 |

Confusion matrix, rows are the label and columns are the prediction:

| | HH | HL | LH | LL | No swing |
| --- | ---: | ---: | ---: | ---: | ---: |
| HH | 554 | 0 | 158 | 0 | 5 |
| HL | 0 | 488 | 0 | 95 | 7 |
| LH | 75 | 0 | 490 | 0 | 15 |
| LL | 0 | 150 | 0 | 541 | 0 |
| No swing | 45 | 86 | 81 | 48 | 4 |

| model | log loss | brier | accuracy | balanced accuracy | macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| classifier | 0.6594 | 0.3796 | 0.7308 | 0.6485 | 0.6204 |
| transition baseline | 0.8989 | 0.5445 | 0.5823 | 0.5127 | 0.4870 |

Share of split gain:

| feature | gain share |
| --- | ---: |
| last_direction | 0.332 |
| distance_to_same_side_pivot | 0.205 |
| micro_last_direction | 0.040 |
| volume_ratio_z | 0.016 |
| active_leg_vs_previous | 0.015 |
| active_reversal_ratio | 0.013 |
| major_active_leg_age | 0.012 |
| swing_magnitude_trend | 0.011 |
| major_confirmation_progress | 0.011 |
| spread_z | 0.010 |
| leg_atr_roll_z | 0.010 |
| atr_pct_z | 0.010 |

## intermediate

trade management. The reversal threshold is 2.5 ATR. The coverage horizon is 47 bars (the training-prefix 0.9 quantile of confirmation distance).

| split | rows | first | last | HH | HL | LH | LL | No swing |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| fit | 2505 | 2024-12-28T14:15:00Z | 2026-02-24T04:00:00Z | 0.260 | 0.200 | 0.198 | 0.253 | 0.089 |
| validation | 449 | 2026-02-25T05:00:00Z | 2026-05-10T20:00:00Z | 0.256 | 0.220 | 0.198 | 0.249 | 0.076 |
| calibration | 652 | 2026-05-11T00:15:00Z | 2026-08-26T14:45:00Z | 0.245 | 0.198 | 0.207 | 0.252 | 0.098 |
| test | 658 | 2026-08-27T05:00:00Z | 2026-12-12T21:30:00Z | 0.207 | 0.179 | 0.229 | 0.289 | 0.096 |

Purged rows: 2 at the validation cut, 1 at the calibration cut, 1 at the test cut. Class weights are inverse frequency on the fit block, capped at 10.

Training swing-to-swing counts. Rows are the previous named relation and columns are the next one.

| | HH | HL | LH | LL |
| --- | ---: | ---: | ---: | ---: |
| HH | 0 | 368 | 0 | 184 |
| HL | 380 | 0 | 226 | 0 |
| LH | 0 | 238 | 0 | 350 |
| LL | 172 | 0 | 362 | 0 |

### Calibration

Temperature 1.1343 was fit on the calibration block, with the legal-transition mask inside the loss. The table is the test block, scored once with that temperature.

| | log loss | brier | ECE |
| --- | ---: | ---: | ---: |
| raw | 0.6166 | 0.3490 | 0.0303 |
| temperature | 0.6267 | 0.3508 | 0.0470 |
| temperature and mask | 0.6150 | 0.3509 | 0.0474 |

### Test

Accuracy 0.7508, balanced accuracy 0.6738, macro F1 0.6554.
Log loss 0.6150 against the transition baseline 0.8945. Skill 0.3125.

| class | precision | recall | f1 | support |
| --- | ---: | ---: | ---: | ---: |
| HH | 0.7926 | 0.7868 | 0.7897 | 136 |
| HL | 0.6897 | 0.8475 | 0.7605 | 118 |
| LH | 0.7159 | 0.8344 | 0.7706 | 151 |
| LL | 0.8387 | 0.8211 | 0.8298 | 190 |
| No swing | 0.3125 | 0.0794 | 0.1266 | 63 |

Confusion matrix, rows are the label and columns are the prediction:

| | HH | HL | LH | LL | No swing |
| --- | ---: | ---: | ---: | ---: | ---: |
| HH | 107 | 0 | 28 | 0 | 1 |
| HL | 0 | 100 | 0 | 16 | 2 |
| LH | 18 | 0 | 126 | 0 | 7 |
| LL | 0 | 33 | 0 | 156 | 1 |
| No swing | 10 | 12 | 22 | 14 | 5 |

| model | log loss | brier | accuracy | balanced accuracy | macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| classifier | 0.6150 | 0.3509 | 0.7508 | 0.6738 | 0.6554 |
| transition baseline | 0.8945 | 0.5419 | 0.5897 | 0.5142 | 0.4876 |

Share of split gain:

| feature | gain share |
| --- | ---: |
| last_direction | 0.279 |
| intermediate_range_position | 0.179 |
| distance_to_same_side_pivot | 0.086 |
| intermediate_last_direction | 0.038 |
| resistance_dist | 0.023 |
| swing_magnitude_trend | 0.018 |
| volume_ratio_z | 0.018 |
| p_low_volatility_range | 0.015 |
| active_leg_vs_previous | 0.014 |
| leg_atr | 0.011 |
| p_high_volatility_range | 0.011 |
| swing_duration_trend | 0.010 |

## major

major trend detection. The reversal threshold is 5 ATR. The coverage horizon is 197 bars (the training-prefix 0.9 quantile of confirmation distance).

| split | rows | first | last | HH | HL | LH | LL | No swing |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| fit | 645 | 2024-12-30T04:30:00Z | 2026-02-23T19:30:00Z | 0.264 | 0.202 | 0.188 | 0.247 | 0.101 |
| validation | 104 | 2026-02-25T14:45:00Z | 2026-05-10T20:30:00Z | 0.365 | 0.221 | 0.115 | 0.202 | 0.096 |
| calibration | 164 | 2026-05-11T03:00:00Z | 2026-08-24T11:30:00Z | 0.244 | 0.183 | 0.195 | 0.250 | 0.128 |
| test | 135 | 2026-08-27T08:00:00Z | 2026-12-11T14:30:00Z | 0.230 | 0.170 | 0.230 | 0.244 | 0.126 |

Purged rows: 1 at the validation cut, 2 at the calibration cut, 1 at the test cut. Class weights are inverse frequency on the fit block, capped at 10.

Training swing-to-swing counts. Rows are the previous named relation and columns are the next one.

| | HH | HL | LH | LL |
| --- | ---: | ---: | ---: | ---: |
| HH | 0 | 93 | 0 | 50 |
| HL | 94 | 0 | 55 | 0 |
| LH | 0 | 56 | 0 | 76 |
| LL | 49 | 0 | 77 | 0 |

### Calibration

Temperature 1.0935 was fit on the calibration block, with the legal-transition mask inside the loss. The table is the test block, scored once with that temperature.

| | log loss | brier | ECE |
| --- | ---: | ---: | ---: |
| raw | 0.9258 | 0.5100 | 0.1370 |
| temperature | 0.9134 | 0.5038 | 0.0867 |
| temperature and mask | 0.8591 | 0.4996 | 0.1019 |

### Test

Accuracy 0.6444, balanced accuracy 0.5949, macro F1 0.5581.
Log loss 0.8591 against the transition baseline 0.9945. Skill 0.1362.

| class | precision | recall | f1 | support |
| --- | ---: | ---: | ---: | ---: |
| HH | 0.7273 | 0.7742 | 0.7500 | 31 |
| HL | 0.5429 | 0.8261 | 0.6552 | 23 |
| LH | 0.7000 | 0.6774 | 0.6885 | 31 |
| LL | 0.6970 | 0.6970 | 0.6970 | 33 |
| No swing | 0.0000 | 0.0000 |  | 17 |

Confusion matrix, rows are the label and columns are the prediction:

| | HH | HL | LH | LL | No swing |
| --- | ---: | ---: | ---: | ---: | ---: |
| HH | 24 | 0 | 7 | 0 | 0 |
| HL | 0 | 19 | 0 | 3 | 1 |
| LH | 8 | 0 | 21 | 0 | 2 |
| LL | 0 | 9 | 0 | 23 | 1 |
| No swing | 1 | 7 | 2 | 7 | 0 |

| model | log loss | brier | accuracy | balanced accuracy | macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| classifier | 0.8591 | 0.4996 | 0.6444 | 0.5949 | 0.5581 |
| transition baseline | 0.9945 | 0.6160 | 0.4444 | 0.4013 | 0.3729 |

Share of split gain:

| feature | gain share |
| --- | ---: |
| last_direction | 0.182 |
| distance_major_low_atr | 0.130 |
| distance_to_same_side_pivot | 0.106 |
| distance_major_high_atr | 0.102 |
| resistance_dist_z | 0.030 |
| major_last_direction | 0.029 |
| major_range_position | 0.027 |
| active_leg_vs_previous | 0.021 |
| intermediate_range_position | 0.019 |
| intermediate_confirmation_progress | 0.018 |
| micro_confirmation_progress | 0.014 |
| micro_leg_atr | 0.014 |

## Validation gate

Positive out-of-sample probability skill relative to the conditional swing-transition baseline. Skill is 1 minus the model log loss divided by the baseline log loss.

| scale | model log loss | baseline log loss | skill |
| --- | ---: | ---: | ---: |
| micro | 0.6594 | 0.8989 | 0.2664 |
| intermediate | 0.6150 | 0.8945 | 0.3125 |
| major | 0.8591 | 0.9945 | 0.1362 |

The gate passes.

## Example model output

intermediate at 2026-12-12T21:30:00Z. The last confirmed relation is HL.

| event | probability |
| --- | ---: |
| HH | 32% |
| HL | 0% |
| LH | 62% |
| LL | 0% |
| No swing | 6% |
