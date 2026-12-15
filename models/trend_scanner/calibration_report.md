# Trend scanner calibration

Scanner 1.1.0 on feature spec 1.0.0.

## Label

`z_h(t) = log(close[t+h] / close[t]) / (realized_vol[t] * sqrt(h)); h* = argmax |z_h| with the shortest horizon winning a tie; strength = z_h*; bullish if strength >= z_min, bearish if strength <= -z_min, else neutral`

Lookforward horizons on 15m bars: 8, 16, 32, 64. The neutral band is ±1 trailing-volatility standard deviations.

## Sample

243744 bars of BTCUSDT 15m, from 2019-12-31T00:00:00Z to 2026-12-12T23:45:00Z.
243660 bars have a forward label. 243186 of them also have a complete feature row. The purge drops 64 train bars and 64 calibration bars whose labels reach the next block.

| split | rows | first | last | bearish | neutral | bullish |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| train | 170166 | 2020-01-05T03:30:00Z | 2024-11-11T16:45:00Z | 0.282 | 0.420 | 0.298 |
| calibration | 36414 | 2024-11-12T09:00:00Z | 2025-11-26T16:15:00Z | 0.303 | 0.396 | 0.301 |
| test | 36478 | 2025-11-27T08:30:00Z | 2026-12-12T07:45:00Z | 0.312 | 0.402 | 0.286 |

Early stopping uses a separate chronological validation block (25525 rows, 2024-02-19T19:45:00Z through 2024-11-11T16:45:00Z); 64 fit rows were purged at that boundary.

## Probability calibration

Temperature 1.0379 was fit on the calibration block. A value above 1 softens the class probabilities. Test scores below use that temperature.

| | log loss | brier | ECE |
| --- | ---: | ---: | ---: |
| before | 1.0548 | 0.6358 | 0.0277 |
| after | 1.0552 | 0.6361 | 0.0250 |

The log loss, Brier score, ECE and reliability below are evaluated on the test block.

Reliability of the temperature-scaled confidence on the test block:

| confidence bin | rows | accuracy | mean confidence |
| --- | ---: | ---: | ---: |
| 0.30–0.40 | 17264 | 0.356 | 0.373 |
| 0.40–0.50 | 13824 | 0.428 | 0.433 |
| 0.50–0.60 | 5042 | 0.648 | 0.544 |
| 0.60–0.70 | 348 | 0.701 | 0.614 |

## Test classification

Accuracy 0.427, balanced accuracy 0.409, macro F1 0.405.
When the model names a direction it is right 0.337 of the time. It recovers 0.314 of the bars whose label has a direction.

| class | precision | recall | f1 | support |
| --- | ---: | ---: | ---: | ---: |
| bearish | 0.352 | 0.283 | 0.314 | 11384 |
| neutral | 0.541 | 0.595 | 0.567 | 14676 |
| bullish | 0.324 | 0.348 | 0.336 | 10418 |

Confusion matrix, rows are the label and columns are the prediction, ordered bearish, neutral, bullish:

| | bearish | neutral | bullish |
| --- | ---: | ---: | ---: |
| bearish | 3219 | 3858 | 4307 |
| neutral | 2689 | 8739 | 3248 |
| bullish | 3241 | 3551 | 3626 |

## Strength

Strength is P(bullish) - P(bearish) after temperature scaling. A bullish lean is positive and a bearish lean is negative.
On the test block its Pearson correlation with the scanned volatility-scaled return is -0.025 and its Spearman correlation is -0.023.

Mean scanned return by the trend the model called:

| prediction | rows | mean strength | mean realized z |
| --- | ---: | ---: | ---: |
| bearish | 9149 | -0.053 | -0.024 |
| neutral | 16148 | -0.009 | -0.030 |
| bullish | 11181 | 0.052 | -0.187 |

Test bars grouped by strength:

| bin | rows | mean strength | mean realized z |
| --- | ---: | ---: | ---: |
| -0.402–-0.064 | 4560 | -0.102 | -0.033 |
| -0.064–-0.039 | 4560 | -0.050 | -0.095 |
| -0.039–-0.020 | 4559 | -0.029 | -0.023 |
| -0.020–-0.002 | 4560 | -0.011 | 0.001 |
| -0.002–0.016 | 4560 | 0.007 | -0.048 |
| 0.016–0.037 | 4559 | 0.026 | -0.129 |
| 0.037–0.062 | 4560 | 0.048 | -0.117 |
| 0.062–0.410 | 4560 | 0.099 | -0.170 |

## Rules on the same test labels

The EMA rule is the sign of `ema_dist` outside ±0.5 ATR. The depth ribbon fires when `|dstack|` reaches 8. The full ribbon fires only on a 12-long stack. Class frequency repeats the most common training class. Trend persistence repeats the strongest completed backward scan.

| rule | accuracy | balanced accuracy | macro F1 | directional precision | directional recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| model | 0.427 | 0.409 | 0.405 | 0.337 | 0.314 |
| ema | 0.328 | 0.328 | 0.327 | 0.297 | 0.331 |
| ribbon_depth | 0.356 | 0.345 | 0.344 | 0.322 | 0.290 |
| ribbon_full | 0.379 | 0.345 | 0.324 | 0.329 | 0.184 |
| class_frequency | 0.402 | 0.333 | 0.191 | — | 0.000 |
| trend_persistence | 0.354 | 0.351 | 0.350 | 0.316 | 0.337 |

## Directional diagnostics

Directional coverage: 0.557; opposite-direction rate among directional predictions: 0.371.

## Feature gain

Share of split gain in the classifier:

| feature | gain share |
| --- | ---: |
| realized_vol_z | 0.452 |
| structure_retracement | 0.150 |
| atr_pct_z | 0.071 |
| volume_ratio_z | 0.053 |
| tstack | 0.048 |
| dstack | 0.046 |
| spread_z | 0.041 |
| structure_persistence | 0.038 |
| support_dist_z | 0.017 |
| rsi_z | 0.017 |
| macd_hist_z | 0.016 |
| phase | 0.015 |

## Holdout

The test block is scored once, after temperature was fit on calibration. The gate is out-of-sample calibration, macro F1, and a higher macro F1 than the training class frequency and the backward trend-persistence rule. On the test labels the scan chose 8 bars 27.4%, 16 bars 22.1%, 32 bars 22.3%, 64 bars 28.2%. Adjacent labels share future closes, so the row count is larger than the number of independent trends.
