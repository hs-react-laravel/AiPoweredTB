# Next swing classification

Swing classifier 1.2.0 on feature spec 1.0.0.
Experiment 1.1.5-B_wf18: .

## Label

The label is the HH, HL, LH, or LL relation of the next confirmed swing when that swing confirms within the coverage horizon. The horizon is the ceiling of the chosen quantile of confirmation distances whose swing confirms inside the training prefix. A fully observed horizon with no named swing is no swing. Rows whose horizon runs past the last bar are dropped. A training row is kept only when its label end is strictly before the next block.

The classes are HH, HL, LH, LL, and No swing. An exact equal pivot is not given a higher or lower name, so those rows are left out. The first pivot on a side has no relation yet and is left out when it falls inside the horizon.

## Sample

241920 bars of BTCUSDT 15m, from 2019-12-31T00:00:00Z to 2026-11-23T23:45:00Z.
Each scale has its own classifier. Training rows whose label window reaches the next block are purged. The test block is scored once.

## micro

entry timing. The reversal threshold is 1 ATR. The coverage horizon is 9 bars (the training-prefix 0.9 quantile of confirmation distance).

| split | rows | first | last | HH | HL | LH | LL | No swing |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| fit | 16236 | 2024-06-07T00:00:00Z | 2026-02-08T18:30:00Z | 0.244 | 0.207 | 0.208 | 0.243 | 0.099 |
| validation | 2776 | 2026-02-08T22:15:00Z | 2026-05-27T22:15:00Z | 0.237 | 0.210 | 0.216 | 0.248 | 0.088 |
| calibration | 2375 | 2026-05-28T00:30:00Z | 2026-08-25T23:00:00Z | 0.246 | 0.208 | 0.211 | 0.249 | 0.086 |
| test | 2391 | 2026-08-26T00:15:00Z | 2026-11-23T22:00:00Z | 0.254 | 0.207 | 0.207 | 0.242 | 0.090 |

Purged rows: 1 at the validation cut, 1 at the calibration cut, 1 at the test cut. Class weights are inverse frequency on the fit block, capped at 10.

Training swing-to-swing counts. Rows are the previous named relation and columns are the next one.

| | HH | HL | LH | LL |
| --- | ---: | ---: | ---: | ---: |
| HH | 0 | 8059 | 0 | 3415 |
| HL | 7796 | 0 | 4983 | 0 |
| LH | 0 | 4731 | 0 | 8002 |
| LL | 3675 | 0 | 7754 | 0 |

### Calibration

Temperature 1.0935 was fit on the calibration block, with the legal-transition mask inside the loss. The table is the test block, scored once with that temperature.

| | log loss | brier | ECE |
| --- | ---: | ---: | ---: |
| raw | 0.6477 | 0.3722 | 0.0292 |
| temperature | 0.6466 | 0.3715 | 0.0301 |
| temperature and mask | 0.6444 | 0.3715 | 0.0289 |

### Test

Accuracy 0.7302, balanced accuracy 0.6454, macro F1 0.6157.
Log loss 0.6444 against the transition baseline 0.8997. Skill 0.2838.

| class | precision | recall | f1 | support |
| --- | ---: | ---: | ---: | ---: |
| HH | 0.8208 | 0.7545 | 0.7863 | 607 |
| HL | 0.6805 | 0.8303 | 0.7480 | 495 |
| LH | 0.6588 | 0.8482 | 0.7416 | 494 |
| LL | 0.7990 | 0.7893 | 0.7941 | 579 |
| No swing | 0.0476 | 0.0046 | 0.0084 | 216 |

Confusion matrix, rows are the label and columns are the prediction:

| | HH | HL | LH | LL | No swing |
| --- | ---: | ---: | ---: | ---: | ---: |
| HH | 458 | 0 | 140 | 0 | 9 |
| HL | 0 | 411 | 0 | 82 | 2 |
| LH | 66 | 0 | 419 | 0 | 9 |
| LL | 0 | 122 | 0 | 457 | 0 |
| No swing | 34 | 71 | 77 | 33 | 1 |

| model | log loss | brier | accuracy | balanced accuracy | macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| classifier | 0.6444 | 0.3715 | 0.7302 | 0.6454 | 0.6157 |
| transition baseline | 0.8997 | 0.5468 | 0.5755 | 0.5054 | 0.4809 |

Share of split gain:

| feature | gain share |
| --- | ---: |
| last_direction | 0.340 |
| distance_to_same_side_pivot | 0.204 |
| micro_last_direction | 0.041 |
| active_leg_vs_previous | 0.018 |
| volume_ratio_z | 0.018 |
| active_reversal_ratio | 0.013 |
| major_active_leg_age | 0.012 |
| swing_magnitude_trend | 0.012 |
| atr_pct_z | 0.011 |
| resistance_dist | 0.011 |
| spread_z | 0.010 |
| active_leg_velocity | 0.010 |

## intermediate

trade management. The reversal threshold is 2.5 ATR. The coverage horizon is 45 bars (the training-prefix 0.9 quantile of confirmation distance).

| split | rows | first | last | HH | HL | LH | LL | No swing |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| fit | 3643 | 2024-06-07T08:00:00Z | 2026-02-08T18:30:00Z | 0.260 | 0.201 | 0.190 | 0.247 | 0.102 |
| validation | 645 | 2026-02-08T23:00:00Z | 2026-05-27T20:00:00Z | 0.237 | 0.202 | 0.205 | 0.259 | 0.098 |
| calibration | 550 | 2026-05-28T07:30:00Z | 2026-08-25T20:30:00Z | 0.245 | 0.204 | 0.207 | 0.242 | 0.102 |
| test | 559 | 2026-08-26T08:45:00Z | 2026-11-23T05:30:00Z | 0.216 | 0.181 | 0.220 | 0.274 | 0.109 |

Purged rows: 1 at the validation cut, 1 at the calibration cut, 1 at the test cut. Class weights are inverse frequency on the fit block, capped at 10.

Training swing-to-swing counts. Rows are the previous named relation and columns are the next one.

| | HH | HL | LH | LL |
| --- | ---: | ---: | ---: | ---: |
| HH | 0 | 1670 | 0 | 772 |
| HL | 1654 | 0 | 1104 | 0 |
| LH | 0 | 1088 | 0 | 1594 |
| LL | 788 | 0 | 1579 | 0 |

### Calibration

Temperature 1.1430 was fit on the calibration block, with the legal-transition mask inside the loss. The table is the test block, scored once with that temperature.

| | log loss | brier | ECE |
| --- | ---: | ---: | ---: |
| raw | 0.6547 | 0.3728 | 0.0292 |
| temperature | 0.6646 | 0.3744 | 0.0519 |
| temperature and mask | 0.6478 | 0.3736 | 0.0274 |

### Test

Accuracy 0.7317, balanced accuracy 0.6599, macro F1 0.6299.
Log loss 0.6478 against the transition baseline 0.9180. Skill 0.2944.

| class | precision | recall | f1 | support |
| --- | ---: | ---: | ---: | ---: |
| HH | 0.7674 | 0.8182 | 0.7920 | 121 |
| HL | 0.6721 | 0.8119 | 0.7354 | 101 |
| LH | 0.7143 | 0.8130 | 0.7605 | 123 |
| LL | 0.7826 | 0.8235 | 0.8025 | 153 |
| No swing | 0.2857 | 0.0328 | 0.0588 | 61 |

Confusion matrix, rows are the label and columns are the prediction:

| | HH | HL | LH | LL | No swing |
| --- | ---: | ---: | ---: | ---: | ---: |
| HH | 99 | 0 | 21 | 0 | 1 |
| HL | 0 | 82 | 0 | 18 | 1 |
| LH | 20 | 0 | 100 | 0 | 3 |
| LL | 0 | 27 | 0 | 126 | 0 |
| No swing | 10 | 13 | 19 | 17 | 2 |

| model | log loss | brier | accuracy | balanced accuracy | macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| classifier | 0.6478 | 0.3736 | 0.7317 | 0.6599 | 0.6299 |
| transition baseline | 0.9180 | 0.5540 | 0.5778 | 0.5140 | 0.4838 |

Share of split gain:

| feature | gain share |
| --- | ---: |
| last_direction | 0.308 |
| intermediate_range_position | 0.161 |
| distance_to_same_side_pivot | 0.105 |
| intermediate_last_direction | 0.027 |
| resistance_dist | 0.020 |
| active_leg_vs_previous | 0.019 |
| swing_magnitude_trend | 0.014 |
| volume_ratio_z | 0.014 |
| leg_atr | 0.013 |
| atr_pct_z | 0.012 |
| active_leg_velocity | 0.012 |
| swing_duration_trend | 0.010 |

## major

major trend detection. The reversal threshold is 5 ATR. The coverage horizon is 207 bars (the training-prefix 0.9 quantile of confirmation distance).

| split | rows | first | last | HH | HL | LH | LL | No swing |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| fit | 882 | 2024-06-07T17:00:00Z | 2026-02-06T05:30:00Z | 0.272 | 0.202 | 0.183 | 0.232 | 0.111 |
| validation | 159 | 2026-02-08T08:15:00Z | 2026-05-26T14:15:00Z | 0.333 | 0.189 | 0.145 | 0.258 | 0.075 |
| calibration | 132 | 2026-05-28T19:45:00Z | 2026-08-24T11:30:00Z | 0.258 | 0.197 | 0.197 | 0.235 | 0.114 |
| test | 116 | 2026-08-27T08:00:00Z | 2026-11-23T14:15:00Z | 0.241 | 0.164 | 0.233 | 0.250 | 0.112 |

Purged rows: 1 at the validation cut, 2 at the calibration cut, 1 at the test cut. Class weights are inverse frequency on the fit block, capped at 10.

Training swing-to-swing counts. Rows are the previous named relation and columns are the next one.

| | HH | HL | LH | LL |
| --- | ---: | ---: | ---: | ---: |
| HH | 0 | 367 | 0 | 215 |
| HL | 415 | 0 | 227 | 0 |
| LH | 0 | 273 | 0 | 304 |
| LL | 169 | 0 | 349 | 0 |

### Calibration

Temperature 1.0456 was fit on the calibration block, with the legal-transition mask inside the loss. The table is the test block, scored once with that temperature.

| | log loss | brier | ECE |
| --- | ---: | ---: | ---: |
| raw | 0.8534 | 0.4874 | 0.0986 |
| temperature | 0.8526 | 0.4855 | 0.0867 |
| temperature and mask | 0.8252 | 0.4856 | 0.0754 |

### Test

Accuracy 0.6293, balanced accuracy 0.5846, macro F1 0.5567.
Log loss 0.8252 against the transition baseline 0.9647. Skill 0.1446.

| class | precision | recall | f1 | support |
| --- | ---: | ---: | ---: | ---: |
| HH | 0.7143 | 0.7143 | 0.7143 | 28 |
| HL | 0.5000 | 0.8421 | 0.6275 | 19 |
| LH | 0.6552 | 0.7037 | 0.6786 | 27 |
| LL | 0.6800 | 0.5862 | 0.6296 | 29 |
| No swing | 0.5000 | 0.0769 | 0.1333 | 13 |

Confusion matrix, rows are the label and columns are the prediction:

| | HH | HL | LH | LL | No swing |
| --- | ---: | ---: | ---: | ---: | ---: |
| HH | 20 | 0 | 8 | 0 | 0 |
| HL | 0 | 16 | 0 | 3 | 0 |
| LH | 8 | 0 | 19 | 0 | 0 |
| LL | 0 | 11 | 0 | 17 | 1 |
| No swing | 0 | 5 | 2 | 5 | 1 |

| model | log loss | brier | accuracy | balanced accuracy | macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| classifier | 0.8252 | 0.4856 | 0.6293 | 0.5846 | 0.5567 |
| transition baseline | 0.9647 | 0.5968 | 0.4828 | 0.4295 | 0.4010 |

Share of split gain:

| feature | gain share |
| --- | ---: |
| last_direction | 0.238 |
| distance_major_low_atr | 0.116 |
| distance_major_high_atr | 0.101 |
| distance_to_same_side_pivot | 0.093 |
| major_range_position | 0.065 |
| major_last_direction | 0.034 |
| active_leg_vs_previous | 0.032 |
| active_reversal_ratio | 0.017 |
| intermediate_leg_atr | 0.016 |
| rsi_z | 0.014 |
| ema_dist_z | 0.013 |
| leg_atr_roll_z | 0.013 |

## Validation gate

Positive out-of-sample probability skill relative to the conditional swing-transition baseline. Skill is 1 minus the model log loss divided by the baseline log loss.

| scale | model log loss | baseline log loss | skill |
| --- | ---: | ---: | ---: |
| micro | 0.6444 | 0.8997 | 0.2838 |
| intermediate | 0.6478 | 0.9180 | 0.2944 |
| major | 0.8252 | 0.9647 | 0.1446 |

The gate passes.

## Example model output

intermediate at 2026-11-23T05:30:00Z. The last confirmed relation is HL.

| event | probability |
| --- | ---: |
| HH | 81% |
| HL | 0% |
| LH | 2% |
| LL | 0% |
| No swing | 17% |
