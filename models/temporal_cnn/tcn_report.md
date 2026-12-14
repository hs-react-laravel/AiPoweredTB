# Temporal CNN

Network 1.0.0 on feature spec 1.0.0.

## Label

`r_h(t) = (close[t+h] - close[t]) / ATR[t]; ATR is Wilder ATR known at t; up if r_h >= band, down if r_h <= -band, otherwise sideways`

Horizons 1, 4, 8. The sideways band is ±0.5 ATR. The receptive field is 29 bars and each window is 32 bars.

## Training

Seed 7. Best validation loss 1.0953 at epoch 5.
Early stopping ended the run.

| epoch | train loss | validation loss |
| ---: | ---: | ---: |
| 1 | 1.0937 | 1.0958 |
| 2 | 1.0886 | 1.0958 |
| 3 | 1.0868 | 1.0973 |
| 4 | 1.0856 | 1.0962 |
| 5 | 1.0844 | 1.0953 |
| 6 | 1.0831 | 1.0997 |
| 7 | 1.0822 | 1.0963 |
| 8 | 1.0810 | 1.0959 |
| 9 | 1.0797 | 1.0989 |
| 10 | 1.0789 | 1.0979 |

243744 bars of BTCUSDT 15m, from 2019-12-31T00:00:00Z to 2026-12-12T23:45:00Z.

Test scores use the restored best checkpoint.

| horizon | rows | log loss | brier | balanced accuracy |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 36482 | 1.0841 | 0.6553 | 0.3757 |
| 4 | 36482 | 1.0945 | 0.6639 | 0.3687 |
| 8 | 36482 | 1.0951 | 0.6643 | 0.3685 |

## Calibration

Temperature is fit on the validation block. Test scores in the table above use it.

| horizon | temperature | log loss before | log loss | ECE before | ECE |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.1781 | 1.0839 | 1.0841 | 0.0486 | 0.0576 |
| 4 | 1.9397 | 1.0968 | 1.0945 | 0.0209 | 0.0094 |
| 8 | 2.2867 | 1.0980 | 1.0951 | 0.0248 | 0.0080 |
