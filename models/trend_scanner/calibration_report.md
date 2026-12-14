# Trend scanner calibration

Scanner 1.0.0 on feature spec 1.0.0.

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

## Probability calibration

Temperature 0.9849 was fit on the calibration block. A value above 1 softens the class probabilities. Test scores below use that temperature.

| | log loss | brier | ECE |
| --- | ---: | ---: | ---: |
| before | 1.0530 | 0.6346 | 0.0301 |
| after | 1.0528 | 0.6344 | 0.0288 |

Reliability of the temperature-scaled confidence on the test block:

| confidence bin | rows | accuracy | mean confidence |
| --- | ---: | ---: | ---: |
| 0.30–0.40 | 17788 | 0.357 | 0.375 |
| 0.40–0.50 | 13787 | 0.445 | 0.432 |
| 0.50–0.60 | 4443 | 0.661 | 0.545 |
| 0.60–0.70 | 460 | 0.741 | 0.616 |

## Test classification

Accuracy 0.432, balanced accuracy 0.415, macro F1 0.412.
When the model names a direction it is right 0.344 of the time. It recovers 0.326 of the bars whose label has a direction.

| class | precision | recall | f1 | support |
| --- | ---: | ---: | ---: | ---: |
| bearish | 0.363 | 0.287 | 0.321 | 11384 |
| neutral | 0.547 | 0.590 | 0.567 | 14676 |
| bullish | 0.330 | 0.368 | 0.348 | 10418 |

Confusion matrix, rows are the label and columns are the prediction, ordered bearish, neutral, bullish:

| | bearish | neutral | bullish |
| --- | ---: | ---: | ---: |
| bearish | 3272 | 3760 | 4352 |
| neutral | 2579 | 8657 | 3440 |
| bullish | 3162 | 3421 | 3835 |

## Strength

Strength is P(bullish) - P(bearish) after temperature scaling. A bullish lean is positive and a bearish lean is negative.
On the test block its Pearson correlation with the scanned volatility-scaled return is -0.013 and its Spearman correlation is -0.013.

Mean scanned return by the trend the model called:

| prediction | rows | mean strength | mean realized z |
| --- | ---: | ---: | ---: |
| bearish | 9013 | -0.048 | -0.038 |
| neutral | 15838 | -0.010 | -0.040 |
| bullish | 11627 | 0.046 | -0.156 |

Test bars grouped by strength:

| bin | rows | mean strength | mean realized z |
| --- | ---: | ---: | ---: |
| -0.238–-0.067 | 4560 | -0.096 | -0.040 |
| -0.067–-0.039 | 4560 | -0.052 | -0.014 |
| -0.039–-0.019 | 4559 | -0.029 | -0.015 |
| -0.019–-0.002 | 4560 | -0.011 | -0.106 |
| -0.002–0.015 | 4560 | 0.006 | -0.110 |
| 0.015–0.036 | 4559 | 0.025 | -0.111 |
| 0.036–0.066 | 4560 | 0.050 | -0.187 |
| 0.066–0.231 | 4560 | 0.097 | -0.031 |

## Rules on the same test labels

The EMA rule is the sign of `ema_dist` outside ±0.5 ATR. The depth ribbon fires when `|dstack|` reaches 8. The full ribbon fires only on a 12-long stack.

| rule | accuracy | balanced accuracy | macro F1 | directional precision | directional recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| model | 0.432 | 0.415 | 0.412 | 0.344 | 0.326 |
| ema | 0.328 | 0.328 | 0.327 | 0.297 | 0.331 |
| ribbon_depth | 0.356 | 0.345 | 0.344 | 0.322 | 0.290 |
| ribbon_full | 0.379 | 0.345 | 0.324 | 0.329 | 0.184 |

## Feature gain

Share of split gain in the classifier:

| feature | gain share |
| --- | ---: |
| realized_vol_z | 0.551 |
| atr_pct_z | 0.100 |
| volume_ratio_z | 0.077 |
| dstack | 0.056 |
| tstack | 0.050 |
| spread_z | 0.047 |
| support_dist_z | 0.024 |
| rsi_z | 0.021 |
| phase | 0.020 |
| macd_hist_z | 0.020 |
| resistance_dist_z | 0.018 |
| ema_dist_z | 0.011 |

## Holdout

The test block is scored once, after temperature was fit on calibration. On the test labels the scan chose 8 bars 27.4%, 16 bars 22.1%, 32 bars 22.3%, 64 bars 28.2%. Adjacent labels share future closes, so the row count is larger than the number of independent trends.
