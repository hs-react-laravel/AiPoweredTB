# Next swing classification

Swing classifier 1.2.0 on feature spec 1.0.0.
Experiment 1.1.3: Historical swing sequence features.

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

Temperature 1.1263 was fit on the calibration block, with the legal-transition mask inside the loss. The table is the test block, scored once with that temperature.

| | log loss | brier | ECE |
| --- | ---: | ---: | ---: |
| raw | 0.6780 | 0.3868 | 0.0296 |
| temperature | 0.6757 | 0.3855 | 0.0150 |
| temperature and mask | 0.6705 | 0.3855 | 0.0130 |

### Test

Accuracy 0.7224, balanced accuracy 0.6438, macro F1 0.6197.
Log loss 0.6705 against the transition baseline 0.8989. Skill 0.2541.

| class | precision | recall | f1 | support |
| --- | ---: | ---: | ---: | ---: |
| HH | 0.8161 | 0.7490 | 0.7811 | 717 |
| HL | 0.6722 | 0.8237 | 0.7403 | 590 |
| LH | 0.6603 | 0.8379 | 0.7386 | 580 |
| LL | 0.7856 | 0.7742 | 0.7799 | 691 |
| No swing | 0.2045 | 0.0341 | 0.0584 | 264 |

Confusion matrix, rows are the label and columns are the prediction:

| | HH | HL | LH | LL | No swing |
| --- | ---: | ---: | ---: | ---: | ---: |
| HH | 537 | 0 | 169 | 0 | 11 |
| HL | 0 | 486 | 0 | 100 | 4 |
| LH | 78 | 0 | 486 | 0 | 16 |
| LL | 0 | 152 | 0 | 535 | 4 |
| No swing | 43 | 85 | 81 | 46 | 9 |

| model | log loss | brier | accuracy | balanced accuracy | macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| classifier | 0.6705 | 0.3855 | 0.7224 | 0.6438 | 0.6197 |
| transition baseline | 0.8989 | 0.5445 | 0.5823 | 0.5127 | 0.4870 |

Share of split gain:

| feature | gain share |
| --- | ---: |
| last_direction | 0.340 |
| distance_to_same_side_pivot | 0.199 |
| active_leg_vs_previous | 0.027 |
| volume_ratio_z | 0.021 |
| active_reversal_ratio | 0.016 |
| swing_magnitude_trend | 0.015 |
| support_dist | 0.015 |
| atr_pct_z | 0.015 |
| last_lh | 0.014 |
| spread_z | 0.014 |
| leg_atr_roll_z | 0.014 |
| p_bear_trending | 0.014 |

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

Temperature 1.1099 was fit on the calibration block, with the legal-transition mask inside the loss. The table is the test block, scored once with that temperature.

| | log loss | brier | ECE |
| --- | ---: | ---: | ---: |
| raw | 0.6206 | 0.3504 | 0.0375 |
| temperature | 0.6300 | 0.3527 | 0.0526 |
| temperature and mask | 0.6138 | 0.3519 | 0.0416 |

### Test

Accuracy 0.7629, balanced accuracy 0.6912, macro F1 0.6775.
Log loss 0.6138 against the transition baseline 0.8945. Skill 0.3138.

| class | precision | recall | f1 | support |
| --- | ---: | ---: | ---: | ---: |
| HH | 0.7754 | 0.7868 | 0.7810 | 136 |
| HL | 0.7222 | 0.8814 | 0.7939 | 118 |
| LH | 0.7283 | 0.8344 | 0.7778 | 151 |
| LL | 0.8533 | 0.8263 | 0.8396 | 190 |
| No swing | 0.4211 | 0.1270 | 0.1951 | 63 |

Confusion matrix, rows are the label and columns are the prediction:

| | HH | HL | LH | LL | No swing |
| --- | ---: | ---: | ---: | ---: | ---: |
| HH | 107 | 0 | 28 | 0 | 1 |
| HL | 0 | 104 | 0 | 13 | 1 |
| LH | 20 | 0 | 126 | 0 | 5 |
| LL | 0 | 29 | 0 | 157 | 4 |
| No swing | 11 | 11 | 19 | 14 | 8 |

| model | log loss | brier | accuracy | balanced accuracy | macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| classifier | 0.6138 | 0.3519 | 0.7629 | 0.6912 | 0.6775 |
| transition baseline | 0.8945 | 0.5419 | 0.5897 | 0.5142 | 0.4876 |

Share of split gain:

| feature | gain share |
| --- | ---: |
| last_direction | 0.366 |
| distance_to_same_side_pivot | 0.193 |
| active_leg_vs_previous | 0.039 |
| ema_dist_z | 0.021 |
| swing_magnitude_trend | 0.020 |
| volume_ratio_z | 0.020 |
| p_low_volatility_range | 0.018 |
| resistance_dist | 0.014 |
| swing_duration_trend | 0.014 |
| leg_atr | 0.013 |
| realized_vol_z | 0.013 |
| p_high_volatility_range | 0.013 |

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

Temperature 0.9419 was fit on the calibration block, with the legal-transition mask inside the loss. The table is the test block, scored once with that temperature.

| | log loss | brier | ECE |
| --- | ---: | ---: | ---: |
| raw | 0.9207 | 0.5144 | 0.0595 |
| temperature | 0.9221 | 0.5174 | 0.0661 |
| temperature and mask | 0.8846 | 0.5190 | 0.0865 |

### Test

Accuracy 0.6444, balanced accuracy 0.6029, macro F1 0.5727.
Log loss 0.8846 against the transition baseline 0.9945. Skill 0.1105.

| class | precision | recall | f1 | support |
| --- | ---: | ---: | ---: | ---: |
| HH | 0.7188 | 0.7419 | 0.7302 | 31 |
| HL | 0.5405 | 0.8696 | 0.6667 | 23 |
| LH | 0.6774 | 0.6774 | 0.6774 | 31 |
| LL | 0.7333 | 0.6667 | 0.6984 | 33 |
| No swing | 0.2000 | 0.0588 | 0.0909 | 17 |

Confusion matrix, rows are the label and columns are the prediction:

| | HH | HL | LH | LL | No swing |
| --- | ---: | ---: | ---: | ---: | ---: |
| HH | 23 | 0 | 8 | 0 | 0 |
| HL | 0 | 20 | 0 | 2 | 1 |
| LH | 8 | 0 | 21 | 0 | 2 |
| LL | 0 | 10 | 0 | 22 | 1 |
| No swing | 1 | 7 | 2 | 6 | 1 |

| model | log loss | brier | accuracy | balanced accuracy | macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| classifier | 0.8846 | 0.5190 | 0.6444 | 0.6029 | 0.5727 |
| transition baseline | 0.9945 | 0.6160 | 0.4444 | 0.4013 | 0.3729 |

Share of split gain:

| feature | gain share |
| --- | ---: |
| last_direction | 0.369 |
| distance_to_same_side_pivot | 0.237 |
| active_leg_vs_previous | 0.057 |
| rsi_z | 0.033 |
| resistance_dist_z | 0.031 |
| active_reversal_ratio | 0.021 |
| dstack | 0.021 |
| ema_dist_z | 0.019 |
| swing_relation_lag_4 | 0.018 |
| support_dist | 0.018 |
| momentum_z | 0.016 |
| structure_retracement | 0.016 |

## Validation gate

Positive out-of-sample probability skill relative to the conditional swing-transition baseline. Skill is 1 minus the model log loss divided by the baseline log loss.

| scale | model log loss | baseline log loss | skill |
| --- | ---: | ---: | ---: |
| micro | 0.6705 | 0.8989 | 0.2541 |
| intermediate | 0.6138 | 0.8945 | 0.3138 |
| major | 0.8846 | 0.9945 | 0.1105 |

The gate passes.

## Example model output

intermediate at 2026-12-12T21:30:00Z. The last confirmed relation is HL.

| event | probability |
| --- | ---: |
| HH | 21% |
| HL | 0% |
| LH | 73% |
| LL | 0% |
| No swing | 7% |
