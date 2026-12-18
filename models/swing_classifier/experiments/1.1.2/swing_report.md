# Next swing classification

Swing classifier 1.2.0 on feature spec 1.0.0.
Experiment 1.1.2: Active leg development features.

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

Temperature 1.1781 was fit on the calibration block, with the legal-transition mask inside the loss. The table is the test block, scored once with that temperature.

| | log loss | brier | ECE |
| --- | ---: | ---: | ---: |
| raw | 0.6808 | 0.3900 | 0.0396 |
| temperature | 0.6754 | 0.3874 | 0.0120 |
| temperature and mask | 0.6713 | 0.3874 | 0.0129 |

### Test

Accuracy 0.7210, balanced accuracy 0.6425, macro F1 0.6186.
Log loss 0.6713 against the transition baseline 0.8989. Skill 0.2531.

| class | precision | recall | f1 | support |
| --- | ---: | ---: | ---: | ---: |
| HH | 0.8232 | 0.7531 | 0.7866 | 717 |
| HL | 0.6580 | 0.8186 | 0.7296 | 590 |
| LH | 0.6608 | 0.8397 | 0.7396 | 580 |
| LL | 0.7910 | 0.7670 | 0.7788 | 691 |
| No swing | 0.2000 | 0.0341 | 0.0583 | 264 |

Confusion matrix, rows are the label and columns are the prediction:

| | HH | HL | LH | LL | No swing |
| --- | ---: | ---: | ---: | ---: | ---: |
| HH | 540 | 0 | 167 | 0 | 10 |
| HL | 0 | 483 | 0 | 99 | 8 |
| LH | 76 | 0 | 487 | 0 | 17 |
| LL | 0 | 160 | 0 | 530 | 1 |
| No swing | 40 | 91 | 83 | 41 | 9 |

| model | log loss | brier | accuracy | balanced accuracy | macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| classifier | 0.6713 | 0.3874 | 0.7210 | 0.6425 | 0.6186 |
| transition baseline | 0.8989 | 0.5445 | 0.5823 | 0.5127 | 0.4870 |

Share of split gain:

| feature | gain share |
| --- | ---: |
| last_direction | 0.339 |
| distance_to_same_side_pivot | 0.202 |
| volume_ratio_z | 0.022 |
| active_leg_vs_previous | 0.022 |
| active_reversal_ratio | 0.018 |
| spread_z | 0.017 |
| leg_atr_roll_z | 0.017 |
| atr_pct_z | 0.017 |
| p_bear_trending | 0.016 |
| realized_vol_z | 0.015 |
| support_dist_z | 0.015 |
| resistance_dist | 0.014 |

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

Temperature 1.1518 was fit on the calibration block, with the legal-transition mask inside the loss. The table is the test block, scored once with that temperature.

| | log loss | brier | ECE |
| --- | ---: | ---: | ---: |
| raw | 0.6364 | 0.3600 | 0.0499 |
| temperature | 0.6480 | 0.3627 | 0.0663 |
| temperature and mask | 0.6309 | 0.3618 | 0.0551 |

### Test

Accuracy 0.7599, balanced accuracy 0.6830, macro F1 0.6670.
Log loss 0.6309 against the transition baseline 0.8945. Skill 0.2948.

| class | precision | recall | f1 | support |
| --- | ---: | ---: | ---: | ---: |
| HH | 0.7794 | 0.7794 | 0.7794 | 136 |
| HL | 0.7266 | 0.8559 | 0.7860 | 118 |
| LH | 0.7191 | 0.8477 | 0.7781 | 151 |
| LL | 0.8503 | 0.8368 | 0.8435 | 190 |
| No swing | 0.3333 | 0.0952 | 0.1481 | 63 |

Confusion matrix, rows are the label and columns are the prediction:

| | HH | HL | LH | LL | No swing |
| --- | ---: | ---: | ---: | ---: | ---: |
| HH | 106 | 0 | 28 | 0 | 2 |
| HL | 0 | 101 | 0 | 14 | 3 |
| LH | 19 | 0 | 128 | 0 | 4 |
| LL | 0 | 28 | 0 | 159 | 3 |
| No swing | 11 | 10 | 22 | 14 | 6 |

| model | log loss | brier | accuracy | balanced accuracy | macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| classifier | 0.6309 | 0.3618 | 0.7599 | 0.6830 | 0.6670 |
| transition baseline | 0.8945 | 0.5419 | 0.5897 | 0.5142 | 0.4876 |

Share of split gain:

| feature | gain share |
| --- | ---: |
| last_direction | 0.367 |
| distance_to_same_side_pivot | 0.179 |
| active_leg_vs_previous | 0.047 |
| volume_ratio_z | 0.022 |
| p_low_volatility_range | 0.019 |
| ema_dist_z | 0.019 |
| leg_atr | 0.018 |
| resistance_dist | 0.017 |
| spread_z | 0.015 |
| p_high_volatility_range | 0.015 |
| realized_vol_z | 0.014 |
| support_dist | 0.014 |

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

Temperature 0.9562 was fit on the calibration block, with the legal-transition mask inside the loss. The table is the test block, scored once with that temperature.

| | log loss | brier | ECE |
| --- | ---: | ---: | ---: |
| raw | 0.9212 | 0.5200 | 0.0933 |
| temperature | 0.9242 | 0.5228 | 0.1179 |
| temperature and mask | 0.8900 | 0.5241 | 0.1367 |

### Test

Accuracy 0.6593, balanced accuracy 0.6158, macro F1 0.5817.
Log loss 0.8900 against the transition baseline 0.9945. Skill 0.1051.

| class | precision | recall | f1 | support |
| --- | ---: | ---: | ---: | ---: |
| HH | 0.7188 | 0.7419 | 0.7302 | 31 |
| HL | 0.5405 | 0.8696 | 0.6667 | 23 |
| LH | 0.6970 | 0.7419 | 0.7188 | 31 |
| LL | 0.7097 | 0.6667 | 0.6875 | 33 |
| No swing | 0.5000 | 0.0588 | 0.1053 | 17 |

Confusion matrix, rows are the label and columns are the prediction:

| | HH | HL | LH | LL | No swing |
| --- | ---: | ---: | ---: | ---: | ---: |
| HH | 23 | 0 | 8 | 0 | 0 |
| HL | 0 | 20 | 0 | 3 | 0 |
| LH | 8 | 0 | 23 | 0 | 0 |
| LL | 0 | 10 | 0 | 22 | 1 |
| No swing | 1 | 7 | 2 | 6 | 1 |

| model | log loss | brier | accuracy | balanced accuracy | macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| classifier | 0.8900 | 0.5241 | 0.6593 | 0.6158 | 0.5817 |
| transition baseline | 0.9945 | 0.6160 | 0.4444 | 0.4013 | 0.3729 |

Share of split gain:

| feature | gain share |
| --- | ---: |
| last_direction | 0.355 |
| distance_to_same_side_pivot | 0.236 |
| active_leg_vs_previous | 0.059 |
| ema_dist_z | 0.034 |
| resistance_dist_z | 0.033 |
| rsi_z | 0.028 |
| active_reversal_ratio | 0.024 |
| momentum_z | 0.024 |
| dstack | 0.020 |
| atr_pct_z | 0.015 |
| structure_retracement | 0.015 |
| support_dist | 0.014 |

## Validation gate

Positive out-of-sample probability skill relative to the conditional swing-transition baseline. Skill is 1 minus the model log loss divided by the baseline log loss.

| scale | model log loss | baseline log loss | skill |
| --- | ---: | ---: | ---: |
| micro | 0.6713 | 0.8989 | 0.2531 |
| intermediate | 0.6309 | 0.8945 | 0.2948 |
| major | 0.8900 | 0.9945 | 0.1051 |

The gate passes.

## Example model output

intermediate at 2026-12-12T21:30:00Z. The last confirmed relation is HL.

| event | probability |
| --- | ---: |
| HH | 27% |
| HL | 0% |
| LH | 69% |
| LL | 0% |
| No swing | 3% |
