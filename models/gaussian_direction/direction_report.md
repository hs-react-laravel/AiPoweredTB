# Gaussian direction

Classifier 1.0.0 on feature spec 1.0.0.

## Label

`r_h(t) = (close[t+h] - close[t]) / ATR[t]; ATR is Wilder ATR known at t; up if r_h >= band, down if r_h <= -band, otherwise sideways`

Horizons 1, 4, 8 on 15m bars. The sideways band is ±0.5 ATR.

## Sample

243744 bars of BTCUSDT 15m, from 2019-12-31T00:00:00Z to 2026-12-12T23:45:00Z.

The prediction API returns the regularized gaussian probabilities. LDA shares one pooled covariance. QDA keeps a covariance per class. Temperature is fit on the validation block. The table is the test block.

## Horizon 1

243730 bars have a forward label. The purge drops 1 train bars and 1 validation bars whose labels reach the next block.

| split | rows | first | last | down | sideways | up |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| train | 170273 | 2020-01-05T03:30:00Z | 2024-11-12T19:30:00Z | 0.172 | 0.651 | 0.177 |
| validation | 36486 | 2024-11-12T20:00:00Z | 2025-11-27T21:15:00Z | 0.198 | 0.601 | 0.200 |
| test | 36488 | 2025-11-27T21:45:00Z | 2026-12-12T23:30:00Z | 0.183 | 0.635 | 0.181 |

Validation log loss for `gaussian` moved from 1.0229 to 0.9713 at temperature 1.6720.
Test log loss moved from 0.9837 to 0.9463. ECE moved from 0.1082 to 0.0467.

| model | log loss | brier | balanced accuracy | ECE | temperature |
| --- | ---: | ---: | ---: | ---: | ---: |
| gaussian | 0.9463 | 0.5494 | 0.3500 | 0.0467 | 1.6720 |
| lda | 0.9019 | 0.5250 | 0.3358 | 0.0298 | 1.1869 |
| qda | 0.9797 | 0.5673 | 0.3516 | 0.0820 | 2.3720 |

Reliability of the calibrated gaussian confidence on the test block:

| confidence bin | rows | accuracy | mean confidence |
| --- | ---: | ---: | ---: |
| 0.0–0.1 | 0 |  |  |
| 0.1–0.2 | 0 |  |  |
| 0.2–0.3 | 0 |  |  |
| 0.3–0.4 | 807 | 0.3978 | 0.3739 |
| 0.4–0.5 | 3298 | 0.4151 | 0.4577 |
| 0.5–0.6 | 20434 | 0.6049 | 0.5690 |
| 0.6–0.7 | 11794 | 0.6828 | 0.6207 |
| 0.7–0.8 | 95 | 0.2947 | 0.7347 |
| 0.8–0.9 | 53 | 0.2075 | 0.8388 |
| 0.9–1.0 | 7 | 0.4286 | 0.9480 |

## Horizon 4

243727 bars have a forward label. The purge drops 4 train bars and 4 validation bars whose labels reach the next block.

| split | rows | first | last | down | sideways | up |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| train | 170268 | 2020-01-05T03:30:00Z | 2024-11-12T18:15:00Z | 0.299 | 0.391 | 0.310 |
| validation | 36483 | 2024-11-12T19:30:00Z | 2025-11-27T20:00:00Z | 0.321 | 0.350 | 0.330 |
| test | 36487 | 2025-11-27T21:15:00Z | 2026-12-12T22:45:00Z | 0.319 | 0.362 | 0.318 |

Validation log loss for `gaussian` moved from 1.1652 to 1.0971 at temperature 8.4824.
Test log loss moved from 1.1553 to 1.0958. ECE moved from 0.1006 to 0.0264.

| model | log loss | brier | balanced accuracy | ECE | temperature |
| --- | ---: | ---: | ---: | ---: | ---: |
| gaussian | 1.0958 | 0.6648 | 0.3546 | 0.0264 | 8.4824 |
| lda | 1.0933 | 0.6631 | 0.3527 | 0.0146 | 2.4086 |
| qda | 1.0963 | 0.6651 | 0.3549 | 0.0263 | 9.9250 |

Reliability of the calibrated gaussian confidence on the test block:

| confidence bin | rows | accuracy | mean confidence |
| --- | ---: | ---: | ---: |
| 0.0–0.1 | 0 |  |  |
| 0.1–0.2 | 0 |  |  |
| 0.2–0.3 | 0 |  |  |
| 0.3–0.4 | 35709 | 0.3744 | 0.3487 |
| 0.4–0.5 | 725 | 0.3697 | 0.4151 |
| 0.5–0.6 | 10 | 0.4000 | 0.5727 |
| 0.6–0.7 | 43 | 0.3721 | 0.6279 |
| 0.7–0.8 | 0 |  |  |
| 0.8–0.9 | 0 |  |  |
| 0.9–1.0 | 0 |  |  |

## Horizon 8

243723 bars have a forward label. The purge drops 8 train bars and 8 validation bars whose labels reach the next block.

| split | rows | first | last | down | sideways | up |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| train | 170261 | 2020-01-05T03:30:00Z | 2024-11-12T16:30:00Z | 0.345 | 0.291 | 0.364 |
| validation | 36478 | 2024-11-12T18:45:00Z | 2025-11-27T18:00:00Z | 0.364 | 0.257 | 0.378 |
| test | 36487 | 2025-11-27T20:15:00Z | 2026-12-12T21:45:00Z | 0.367 | 0.267 | 0.366 |

Validation log loss for `gaussian` moved from 1.1455 to 1.0956 at temperature 5.5094.
Test log loss moved from 1.1463 to 1.0956. ECE moved from 0.0636 to 0.0272.

| model | log loss | brier | balanced accuracy | ECE | temperature |
| --- | ---: | ---: | ---: | ---: | ---: |
| gaussian | 1.0956 | 0.6645 | 0.3581 | 0.0272 | 5.5094 |
| lda | 1.0862 | 0.6588 | 0.3549 | 0.0085 | 0.9490 |
| qda | 1.0969 | 0.6653 | 0.3607 | 0.0203 | 9.9250 |

Reliability of the calibrated gaussian confidence on the test block:

| confidence bin | rows | accuracy | mean confidence |
| --- | ---: | ---: | ---: |
| 0.0–0.1 | 0 |  |  |
| 0.1–0.2 | 0 |  |  |
| 0.2–0.3 | 0 |  |  |
| 0.3–0.4 | 33740 | 0.3730 | 0.3465 |
| 0.4–0.5 | 2649 | 0.4077 | 0.4364 |
| 0.5–0.6 | 54 | 0.4444 | 0.5268 |
| 0.6–0.7 | 44 | 0.2500 | 0.6388 |
| 0.7–0.8 | 0 |  |  |
| 0.8–0.9 | 0 |  |  |
| 0.9–1.0 | 0 |  |  |
