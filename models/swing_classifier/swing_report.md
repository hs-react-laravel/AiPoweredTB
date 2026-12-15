# Next swing classification

Swing classifier 1.0.0 on feature spec 1.0.0.

## Label

The label is the HH, HL, LH, or LL relation of the next confirmed swing when that swing confirms within the coverage horizon. The horizon is the ceiling of the chosen quantile of confirmation distances whose swing confirms inside the training prefix. A fully observed horizon with no named swing is no swing. Rows whose horizon runs past the last bar are dropped. A training row is kept only when its label end is strictly before the next block.

The classes are HH, HL, LH, LL, and No swing. An exact equal pivot is not given a higher or lower name, so those rows are left out. The first pivot on a side has no relation yet and is left out when it falls inside the horizon.

## Sample

243744 bars of BTCUSDT 15m, from 2019-12-31T00:00:00Z to 2026-12-12T23:45:00Z.
Each scale has its own classifier. Training rows whose label window reaches the next block are purged. The test block is scored once.

## micro

entry timing. The reversal threshold is 1 ATR. The coverage horizon is 9 bars (the training-prefix 0.9 quantile of confirmation distance).

| split | rows | first | last | HH | HL | LH | LL | No swing |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| fit | 144423 | 2020-01-05T03:30:00Z | 2024-02-19T12:30:00Z | 0.251 | 0.214 | 0.225 | 0.212 | 0.098 |
| validation | 25487 | 2024-02-19T13:30:00Z | 2024-11-11T06:15:00Z | 0.257 | 0.219 | 0.215 | 0.213 | 0.097 |
| calibration | 36550 | 2024-11-11T07:00:00Z | 2025-11-27T02:30:00Z | 0.262 | 0.194 | 0.198 | 0.241 | 0.104 |
| test | 36544 | 2025-11-27T03:30:00Z | 2026-12-12T23:30:00Z | 0.238 | 0.213 | 0.223 | 0.237 | 0.089 |

Purged rows: 3 at the validation cut, 2 at the calibration cut, 3 at the test cut. Class weights are inverse frequency on the fit block, capped at 10.

Training swing-to-swing counts. Rows are the previous named relation and columns are the next one.

| | HH | HL | LH | LL |
| --- | ---: | ---: | ---: | ---: |
| HH | 0 | 6133 | 0 | 2562 |
| HL | 5904 | 0 | 3832 | 0 |
| LH | 0 | 3611 | 0 | 6043 |
| LL | 2789 | 0 | 5825 | 0 |

### Calibration

Temperature 1.0149 was fit on the calibration block, with the legal-transition mask inside the loss. The table is the test block, scored once with that temperature.

| | log loss | brier | ECE |
| --- | ---: | ---: | ---: |
| raw | 0.6369 | 0.3622 | 0.0381 |
| temperature | 0.6375 | 0.3626 | 0.0413 |
| temperature and mask | 0.6373 | 0.3626 | 0.0412 |

### Test

Accuracy 0.7546, balanced accuracy 0.6688, macro F1 0.6507.
Log loss 0.6373 against the transition baseline 0.8966. Skill 0.2892.

| class | precision | recall | f1 | support |
| --- | ---: | ---: | ---: | ---: |
| HH | 0.8074 | 0.7981 | 0.8027 | 8709 |
| HL | 0.7351 | 0.8595 | 0.7924 | 7780 |
| LH | 0.7182 | 0.8290 | 0.7696 | 8153 |
| LL | 0.8252 | 0.8129 | 0.8190 | 8653 |
| No swing | 0.1606 | 0.0446 | 0.0698 | 3249 |

Confusion matrix, rows are the label and columns are the prediction:

| | HH | HL | LH | LL | No swing |
| --- | ---: | ---: | ---: | ---: | ---: |
| HH | 6951 | 0 | 1484 | 0 | 274 |
| HL | 0 | 6687 | 0 | 995 | 98 |
| LH | 1065 | 0 | 6759 | 0 | 329 |
| LL | 0 | 1562 | 0 | 7034 | 57 |
| No swing | 593 | 848 | 1168 | 495 | 145 |

| model | log loss | brier | accuracy | balanced accuracy | macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| classifier | 0.6373 | 0.3626 | 0.7546 | 0.6688 | 0.6507 |
| transition baseline | 0.8966 | 0.5455 | 0.5820 | 0.5108 | 0.4870 |

Share of split gain:

| feature | gain share |
| --- | ---: |
| last_direction | 0.468 |
| leg_atr | 0.173 |
| support_dist | 0.066 |
| resistance_dist | 0.057 |
| structure_retracement | 0.022 |
| atr_pct_z | 0.018 |
| dstack | 0.016 |
| spread_z | 0.016 |
| realized_vol_z | 0.015 |
| ema_dist_z | 0.015 |
| last_ll | 0.015 |
| resistance_dist_z | 0.014 |

## intermediate

trade management. The reversal threshold is 2.5 ATR. The coverage horizon is 45 bars (the training-prefix 0.9 quantile of confirmation distance).

| split | rows | first | last | HH | HL | LH | LL | No swing |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| fit | 144462 | 2020-01-05T03:30:00Z | 2024-02-19T14:00:00Z | 0.256 | 0.209 | 0.221 | 0.216 | 0.097 |
| validation | 25495 | 2024-02-19T15:45:00Z | 2024-11-11T05:15:00Z | 0.279 | 0.202 | 0.201 | 0.213 | 0.105 |
| calibration | 36497 | 2024-11-11T07:00:00Z | 2025-11-26T16:00:00Z | 0.281 | 0.181 | 0.204 | 0.238 | 0.096 |
| test | 36558 | 2025-11-27T03:30:00Z | 2026-12-12T22:45:00Z | 0.238 | 0.192 | 0.210 | 0.246 | 0.114 |

Purged rows: 6 at the validation cut, 6 at the calibration cut, 45 at the test cut. Class weights are inverse frequency on the fit block, capped at 10.

Training swing-to-swing counts. Rows are the previous named relation and columns are the next one.

| | HH | HL | LH | LL |
| --- | ---: | ---: | ---: | ---: |
| HH | 0 | 1253 | 0 | 566 |
| HL | 1232 | 0 | 856 | 0 |
| LH | 0 | 834 | 0 | 1198 |
| LL | 588 | 0 | 1176 | 0 |

### Calibration

Temperature 0.9777 was fit on the calibration block, with the legal-transition mask inside the loss. The table is the test block, scored once with that temperature.

| | log loss | brier | ECE |
| --- | ---: | ---: | ---: |
| raw | 0.6765 | 0.3816 | 0.0343 |
| temperature | 0.6766 | 0.3814 | 0.0332 |
| temperature and mask | 0.6746 | 0.3813 | 0.0327 |

### Test

Accuracy 0.7438, balanced accuracy 0.6755, macro F1 0.6492.
Log loss 0.6746 against the transition baseline 0.9266. Skill 0.2720.

| class | precision | recall | f1 | support |
| --- | ---: | ---: | ---: | ---: |
| HH | 0.7740 | 0.8213 | 0.7969 | 8700 |
| HL | 0.7493 | 0.8476 | 0.7954 | 7023 |
| LH | 0.7278 | 0.8099 | 0.7667 | 7668 |
| LL | 0.7805 | 0.8549 | 0.8160 | 9008 |
| No swing | 0.1851 | 0.0438 | 0.0708 | 4159 |

Confusion matrix, rows are the label and columns are the prediction:

| | HH | HL | LH | LL | No swing |
| --- | ---: | ---: | ---: | ---: | ---: |
| HH | 7145 | 0 | 1208 | 0 | 347 |
| HL | 0 | 5953 | 0 | 960 | 110 |
| LH | 1184 | 0 | 6210 | 0 | 274 |
| LL | 0 | 1237 | 0 | 7701 | 70 |
| No swing | 902 | 755 | 1114 | 1206 | 182 |

| model | log loss | brier | accuracy | balanced accuracy | macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| classifier | 0.6746 | 0.3813 | 0.7438 | 0.6755 | 0.6492 |
| transition baseline | 0.9266 | 0.5575 | 0.5742 | 0.5188 | 0.4860 |

Share of split gain:

| feature | gain share |
| --- | ---: |
| last_direction | 0.437 |
| leg_atr | 0.168 |
| dstack | 0.066 |
| support_dist | 0.057 |
| resistance_dist | 0.055 |
| structure_retracement | 0.049 |
| atr_pct_z | 0.023 |
| last_ll | 0.017 |
| tstack | 0.017 |
| last_hl | 0.015 |
| realized_vol_z | 0.014 |
| bars_since_swing | 0.014 |

## major

major trend detection. The reversal threshold is 5 ATR. The coverage horizon is 213 bars (the training-prefix 0.9 quantile of confirmation distance).

| split | rows | first | last | HH | HL | LH | LL | No swing |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| fit | 144362 | 2020-01-05T03:30:00Z | 2024-02-17T20:30:00Z | 0.278 | 0.196 | 0.169 | 0.261 | 0.098 |
| validation | 25494 | 2024-02-18T22:00:00Z | 2024-11-10T22:00:00Z | 0.295 | 0.158 | 0.138 | 0.298 | 0.110 |
| calibration | 36218 | 2024-11-11T07:00:00Z | 2025-11-25T17:15:00Z | 0.292 | 0.207 | 0.170 | 0.262 | 0.070 |
| test | 36441 | 2025-11-27T03:30:00Z | 2026-12-11T17:30:00Z | 0.283 | 0.184 | 0.139 | 0.312 | 0.082 |

Purged rows: 101 at the validation cut, 35 at the calibration cut, 136 at the test cut. Class weights are inverse frequency on the fit block, capped at 10.

Training swing-to-swing counts. Rows are the previous named relation and columns are the next one.

| | HH | HL | LH | LL |
| --- | ---: | ---: | ---: | ---: |
| HH | 0 | 260 | 0 | 160 |
| HL | 304 | 0 | 165 | 0 |
| LH | 0 | 209 | 0 | 216 |
| LL | 117 | 0 | 259 | 0 |

### Calibration

Temperature 1.0853 was fit on the calibration block, with the legal-transition mask inside the loss. The table is the test block, scored once with that temperature.

| | log loss | brier | ECE |
| --- | ---: | ---: | ---: |
| raw | 0.7663 | 0.4118 | 0.0374 |
| temperature | 0.7680 | 0.4106 | 0.0262 |
| temperature and mask | 0.7274 | 0.4102 | 0.0413 |

### Test

Accuracy 0.7189, balanced accuracy 0.6183, macro F1 0.6000.
Log loss 0.7274 against the transition baseline 0.8763. Skill 0.1700.

| class | precision | recall | f1 | support |
| --- | ---: | ---: | ---: | ---: |
| HH | 0.8430 | 0.8118 | 0.8271 | 10317 |
| HL | 0.6271 | 0.6692 | 0.6474 | 6710 |
| LH | 0.6489 | 0.7727 | 0.7054 | 5060 |
| LL | 0.7843 | 0.8270 | 0.8051 | 11352 |
| No swing | 0.0244 | 0.0110 | 0.0152 | 3002 |

Confusion matrix, rows are the label and columns are the prediction:

| | HH | HL | LH | LL | No swing |
| --- | ---: | ---: | ---: | ---: | ---: |
| HH | 8375 | 0 | 1826 | 0 | 116 |
| HL | 0 | 4490 | 0 | 1770 | 450 |
| LH | 923 | 0 | 3910 | 0 | 227 |
| LL | 0 | 1440 | 0 | 9388 | 524 |
| No swing | 637 | 1230 | 290 | 812 | 33 |

| model | log loss | brier | accuracy | balanced accuracy | macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| classifier | 0.7274 | 0.4102 | 0.7189 | 0.6183 | 0.6000 |
| transition baseline | 0.8763 | 0.5345 | 0.5529 | 0.4377 | 0.3631 |

Share of split gain:

| feature | gain share |
| --- | ---: |
| last_direction | 0.359 |
| leg_atr | 0.250 |
| structure_retracement | 0.067 |
| tstack | 0.066 |
| resistance_dist | 0.060 |
| bars_since_swing | 0.054 |
| support_dist | 0.033 |
| structure_persistence | 0.026 |
| last_ll | 0.019 |
| last_hl | 0.014 |
| dstack | 0.013 |
| structure_side | 0.009 |

## Validation gate

Positive out-of-sample probability skill relative to the conditional swing-transition baseline. Skill is 1 minus the model log loss divided by the baseline log loss.

| scale | model log loss | baseline log loss | skill |
| --- | ---: | ---: | ---: |
| micro | 0.6373 | 0.8966 | 0.2892 |
| intermediate | 0.6746 | 0.9266 | 0.2720 |
| major | 0.7274 | 0.8763 | 0.1700 |

The gate passes.

## Example model output

intermediate at 2026-12-12T22:45:00Z. The last confirmed relation is HL.

| event | probability |
| --- | ---: |
| HH | 36% |
| HL | 0% |
| LH | 54% |
| LL | 0% |
| No swing | 10% |
