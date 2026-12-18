# Next swing classification

Swing classifier 1.1.0 on feature spec 1.0.0.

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

Temperature 1.1181 was fit on the calibration block, with the legal-transition mask inside the loss. The table is the test block, scored once with that temperature.

| | log loss | brier | ECE |
| --- | ---: | ---: | ---: |
| raw | 0.6907 | 0.3946 | 0.0278 |
| temperature | 0.6894 | 0.3938 | 0.0152 |
| temperature and mask | 0.6859 | 0.3937 | 0.0131 |

### Test

Accuracy 0.7238, balanced accuracy 0.6465, macro F1 0.6268.
Log loss 0.6859 against the transition baseline 0.8989. Skill 0.2369.

| class | precision | recall | f1 | support |
| --- | ---: | ---: | ---: | ---: |
| HH | 0.8160 | 0.7545 | 0.7841 | 717 |
| HL | 0.6771 | 0.8102 | 0.7377 | 590 |
| LH | 0.6737 | 0.8259 | 0.7421 | 580 |
| LL | 0.7819 | 0.7887 | 0.7853 | 691 |
| No swing | 0.2154 | 0.0530 | 0.0851 | 264 |

Confusion matrix, rows are the label and columns are the prediction:

| | HH | HL | LH | LL | No swing |
| --- | ---: | ---: | ---: | ---: | ---: |
| HH | 541 | 0 | 153 | 0 | 23 |
| HL | 0 | 478 | 0 | 107 | 5 |
| LH | 81 | 0 | 479 | 0 | 20 |
| LL | 0 | 143 | 0 | 545 | 3 |
| No swing | 41 | 85 | 79 | 45 | 14 |

| model | log loss | brier | accuracy | balanced accuracy | macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| classifier | 0.6859 | 0.3937 | 0.7238 | 0.6465 | 0.6268 |
| transition baseline | 0.8989 | 0.5445 | 0.5823 | 0.5127 | 0.4870 |

Share of split gain:

| feature | gain share |
| --- | ---: |
| last_direction | 0.336 |
| leg_atr | 0.120 |
| support_dist | 0.055 |
| resistance_dist | 0.051 |
| volume_ratio_z | 0.032 |
| leg_atr_roll_z | 0.029 |
| atr_pct_z | 0.022 |
| spread_z | 0.021 |
| realized_vol_z | 0.019 |
| support_dist_z | 0.019 |
| p_bear_trending | 0.019 |
| ema_dist_z | 0.018 |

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

Temperature 1.0379 was fit on the calibration block, with the legal-transition mask inside the loss. The table is the test block, scored once with that temperature.

| | log loss | brier | ECE |
| --- | ---: | ---: | ---: |
| raw | 0.6708 | 0.3749 | 0.0482 |
| temperature | 0.6745 | 0.3761 | 0.0542 |
| temperature and mask | 0.6588 | 0.3753 | 0.0452 |

### Test

Accuracy 0.7477, balanced accuracy 0.6808, macro F1 0.6681.
Log loss 0.6588 against the transition baseline 0.8945. Skill 0.2635.

| class | precision | recall | f1 | support |
| --- | ---: | ---: | ---: | ---: |
| HH | 0.7589 | 0.7868 | 0.7726 | 136 |
| HL | 0.6913 | 0.8729 | 0.7715 | 118 |
| LH | 0.7160 | 0.8013 | 0.7562 | 151 |
| LL | 0.8588 | 0.8000 | 0.8283 | 190 |
| No swing | 0.4091 | 0.1429 | 0.2118 | 63 |

Confusion matrix, rows are the label and columns are the prediction:

| | HH | HL | LH | LL | No swing |
| --- | ---: | ---: | ---: | ---: | ---: |
| HH | 107 | 0 | 28 | 0 | 1 |
| HL | 0 | 103 | 0 | 11 | 4 |
| LH | 24 | 0 | 121 | 0 | 6 |
| LL | 0 | 36 | 0 | 152 | 2 |
| No swing | 10 | 10 | 20 | 14 | 9 |

| model | log loss | brier | accuracy | balanced accuracy | macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| classifier | 0.6588 | 0.3753 | 0.7477 | 0.6808 | 0.6681 |
| transition baseline | 0.8945 | 0.5419 | 0.5897 | 0.5142 | 0.4876 |

Share of split gain:

| feature | gain share |
| --- | ---: |
| last_direction | 0.386 |
| leg_atr | 0.112 |
| resistance_dist | 0.043 |
| support_dist | 0.040 |
| dstack | 0.034 |
| volume_ratio_z | 0.027 |
| bars_since_swing | 0.027 |
| leg_atr_roll_z | 0.027 |
| ema_dist_z | 0.023 |
| p_low_volatility_range | 0.020 |
| spread_z | 0.018 |
| support_dist_z | 0.018 |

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

Temperature 0.9143 was fit on the calibration block, with the legal-transition mask inside the loss. The table is the test block, scored once with that temperature.

| | log loss | brier | ECE |
| --- | ---: | ---: | ---: |
| raw | 0.9281 | 0.5223 | 0.1350 |
| temperature | 0.9267 | 0.5239 | 0.0936 |
| temperature and mask | 0.8814 | 0.5199 | 0.1019 |

### Test

Accuracy 0.6370, balanced accuracy 0.5897, macro F1 0.5788.
Log loss 0.8814 against the transition baseline 0.9945. Skill 0.1138.

| class | precision | recall | f1 | support |
| --- | ---: | ---: | ---: | ---: |
| HH | 0.7500 | 0.7742 | 0.7619 | 31 |
| HL | 0.5000 | 0.6522 | 0.5660 | 23 |
| LH | 0.7500 | 0.6774 | 0.7119 | 31 |
| LL | 0.6857 | 0.7273 | 0.7059 | 33 |
| No swing | 0.2000 | 0.1176 | 0.1481 | 17 |

Confusion matrix, rows are the label and columns are the prediction:

| | HH | HL | LH | LL | No swing |
| --- | ---: | ---: | ---: | ---: | ---: |
| HH | 24 | 0 | 5 | 0 | 2 |
| HL | 0 | 15 | 0 | 6 | 2 |
| LH | 7 | 0 | 21 | 0 | 3 |
| LL | 0 | 8 | 0 | 24 | 1 |
| No swing | 1 | 7 | 2 | 5 | 2 |

| model | log loss | brier | accuracy | balanced accuracy | macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| classifier | 0.8814 | 0.5199 | 0.6370 | 0.5897 | 0.5788 |
| transition baseline | 0.9945 | 0.6160 | 0.4444 | 0.4013 | 0.3729 |

Share of split gain:

| feature | gain share |
| --- | ---: |
| last_direction | 0.370 |
| leg_atr | 0.125 |
| support_dist | 0.081 |
| dstack | 0.071 |
| resistance_dist | 0.058 |
| resistance_dist_z | 0.044 |
| leg_atr_roll_z | 0.025 |
| bars_since_swing | 0.024 |
| momentum_z | 0.023 |
| structure_retracement | 0.019 |
| rsi_z | 0.018 |
| atr_pct_z | 0.017 |

## Validation gate

Positive out-of-sample probability skill relative to the conditional swing-transition baseline. Skill is 1 minus the model log loss divided by the baseline log loss.

| scale | model log loss | baseline log loss | skill |
| --- | ---: | ---: | ---: |
| micro | 0.6859 | 0.8989 | 0.2369 |
| intermediate | 0.6588 | 0.8945 | 0.2635 |
| major | 0.8814 | 0.9945 | 0.1138 |

The gate passes.

## Example model output

intermediate at 2026-12-12T21:30:00Z. The last confirmed relation is HL.

| event | probability |
| --- | ---: |
| HH | 25% |
| HL | 0% |
| LH | 72% |
| LL | 0% |
| No swing | 4% |
