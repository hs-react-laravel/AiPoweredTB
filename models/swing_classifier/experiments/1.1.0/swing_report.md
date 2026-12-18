# Next swing classification

Swing classifier 1.2.0 on feature spec 1.0.0.
Experiment 1.1.0: Event-based baseline (720d).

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

Temperature 1.0607 was fit on the calibration block, with the legal-transition mask inside the loss. The table is the test block, scored once with that temperature.

| | log loss | brier | ECE |
| --- | ---: | ---: | ---: |
| raw | 0.6865 | 0.3926 | 0.0143 |
| temperature | 0.6874 | 0.3926 | 0.0190 |
| temperature and mask | 0.6827 | 0.3925 | 0.0184 |

### Test

Accuracy 0.7224, balanced accuracy 0.6482, macro F1 0.6321.
Log loss 0.6827 against the transition baseline 0.8989. Skill 0.2405.

| class | precision | recall | f1 | support |
| --- | ---: | ---: | ---: | ---: |
| HH | 0.8295 | 0.7531 | 0.7895 | 717 |
| HL | 0.6667 | 0.8136 | 0.7328 | 590 |
| LH | 0.6756 | 0.8259 | 0.7432 | 580 |
| LL | 0.7876 | 0.7728 | 0.7801 | 691 |
| No swing | 0.2381 | 0.0758 | 0.1149 | 264 |

Confusion matrix, rows are the label and columns are the prediction:

| | HH | HL | LH | LL | No swing |
| --- | ---: | ---: | ---: | ---: | ---: |
| HH | 540 | 0 | 153 | 0 | 24 |
| HL | 0 | 480 | 0 | 99 | 11 |
| LH | 75 | 0 | 479 | 0 | 26 |
| LL | 0 | 154 | 0 | 534 | 3 |
| No swing | 36 | 86 | 77 | 45 | 20 |

| model | log loss | brier | accuracy | balanced accuracy | macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| classifier | 0.6827 | 0.3925 | 0.7224 | 0.6482 | 0.6321 |
| transition baseline | 0.8989 | 0.5445 | 0.5823 | 0.5127 | 0.4870 |

Share of split gain:

| feature | gain share |
| --- | ---: |
| last_direction | 0.368 |
| leg_atr | 0.136 |
| support_dist | 0.056 |
| resistance_dist | 0.053 |
| volume_ratio_z | 0.033 |
| atr_pct_z | 0.023 |
| spread_z | 0.023 |
| ema_dist_z | 0.022 |
| realized_vol_z | 0.020 |
| support_dist_z | 0.020 |
| p_bear_trending | 0.020 |
| macd_hist_z | 0.018 |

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

Temperature 1.0607 was fit on the calibration block, with the legal-transition mask inside the loss. The table is the test block, scored once with that temperature.

| | log loss | brier | ECE |
| --- | ---: | ---: | ---: |
| raw | 0.6668 | 0.3734 | 0.0435 |
| temperature | 0.6725 | 0.3751 | 0.0530 |
| temperature and mask | 0.6579 | 0.3744 | 0.0434 |

### Test

Accuracy 0.7447, balanced accuracy 0.6796, macro F1 0.6692.
Log loss 0.6579 against the transition baseline 0.8945. Skill 0.2645.

| class | precision | recall | f1 | support |
| --- | ---: | ---: | ---: | ---: |
| HH | 0.7660 | 0.7941 | 0.7798 | 136 |
| HL | 0.7014 | 0.8559 | 0.7710 | 118 |
| LH | 0.7229 | 0.7947 | 0.7571 | 151 |
| LL | 0.8436 | 0.7947 | 0.8184 | 190 |
| No swing | 0.3571 | 0.1587 | 0.2198 | 63 |

Confusion matrix, rows are the label and columns are the prediction:

| | HH | HL | LH | LL | No swing |
| --- | ---: | ---: | ---: | ---: | ---: |
| HH | 108 | 0 | 25 | 0 | 3 |
| HL | 0 | 101 | 0 | 14 | 3 |
| LH | 23 | 0 | 120 | 0 | 8 |
| LL | 0 | 35 | 0 | 151 | 4 |
| No swing | 10 | 8 | 21 | 14 | 10 |

| model | log loss | brier | accuracy | balanced accuracy | macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| classifier | 0.6579 | 0.3744 | 0.7447 | 0.6796 | 0.6692 |
| transition baseline | 0.8945 | 0.5419 | 0.5897 | 0.5142 | 0.4876 |

Share of split gain:

| feature | gain share |
| --- | ---: |
| last_direction | 0.396 |
| leg_atr | 0.132 |
| resistance_dist | 0.043 |
| support_dist | 0.043 |
| dstack | 0.033 |
| bars_since_swing | 0.031 |
| volume_ratio_z | 0.030 |
| p_low_volatility_range | 0.022 |
| spread_z | 0.020 |
| momentum_z | 0.019 |
| realized_vol_z | 0.019 |
| rsi_z | 0.018 |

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

Temperature 0.9210 was fit on the calibration block, with the legal-transition mask inside the loss. The table is the test block, scored once with that temperature.

| | log loss | brier | ECE |
| --- | ---: | ---: | ---: |
| raw | 0.9576 | 0.5364 | 0.1070 |
| temperature | 0.9583 | 0.5382 | 0.1542 |
| temperature and mask | 0.9214 | 0.5374 | 0.0974 |

### Test

Accuracy 0.6296, balanced accuracy 0.5780, macro F1 0.5551.
Log loss 0.9214 against the transition baseline 0.9945. Skill 0.0735.

| class | precision | recall | f1 | support |
| --- | ---: | ---: | ---: | ---: |
| HH | 0.6970 | 0.7419 | 0.7188 | 31 |
| HL | 0.5000 | 0.6522 | 0.5660 | 23 |
| LH | 0.7097 | 0.7097 | 0.7097 | 31 |
| LL | 0.6486 | 0.7273 | 0.6857 | 33 |
| No swing | 0.2500 | 0.0588 | 0.0952 | 17 |

Confusion matrix, rows are the label and columns are the prediction:

| | HH | HL | LH | LL | No swing |
| --- | ---: | ---: | ---: | ---: | ---: |
| HH | 23 | 0 | 7 | 0 | 1 |
| HL | 0 | 15 | 0 | 7 | 1 |
| LH | 9 | 0 | 22 | 0 | 0 |
| LL | 0 | 8 | 0 | 24 | 1 |
| No swing | 1 | 7 | 2 | 6 | 1 |

| model | log loss | brier | accuracy | balanced accuracy | macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| classifier | 0.9214 | 0.5374 | 0.6296 | 0.5780 | 0.5551 |
| transition baseline | 0.9945 | 0.6160 | 0.4444 | 0.4013 | 0.3729 |

Share of split gain:

| feature | gain share |
| --- | ---: |
| last_direction | 0.367 |
| leg_atr | 0.131 |
| support_dist | 0.078 |
| dstack | 0.076 |
| resistance_dist | 0.060 |
| resistance_dist_z | 0.040 |
| momentum_z | 0.027 |
| bars_since_swing | 0.025 |
| rsi_z | 0.025 |
| structure_retracement | 0.025 |
| ema_dist_z | 0.021 |
| atr_pct_z | 0.018 |

## Validation gate

Positive out-of-sample probability skill relative to the conditional swing-transition baseline. Skill is 1 minus the model log loss divided by the baseline log loss.

| scale | model log loss | baseline log loss | skill |
| --- | ---: | ---: | ---: |
| micro | 0.6827 | 0.8989 | 0.2405 |
| intermediate | 0.6579 | 0.8945 | 0.2645 |
| major | 0.9214 | 0.9945 | 0.0735 |

The gate passes.

## Example model output

intermediate at 2026-12-12T21:30:00Z. The last confirmed relation is HL.

| event | probability |
| --- | ---: |
| HH | 26% |
| HL | 0% |
| LH | 67% |
| LL | 0% |
| No swing | 7% |
