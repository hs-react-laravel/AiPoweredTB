# Market regime detection

Regime detector 1.0.0 on feature spec 1.0.0.

## Observations

Every column is known at the bar close. Trend strength looks backward.

- `log_return`: log(close[t] / close[t-1])
- `realized_vol`: sample std (ddof=1) of log close-to-close returns over vol_window bars
- `trend_strength`: log(close[t] / close[t-h]) / (realized_vol[t] * sqrt(h)); h is trend_horizon and the window ends at t
- `volume_behavior`: log(volume / SMA(volume, volume_window))

## Sample

243709 complete bars of BTCUSDT 15m, from 2019-12-31T05:00:00Z to 2026-12-12T23:45:00Z.
The training prefix is 170596 bars through 2024-11-11T09:30:00Z. The test block is 73113 bars from 2024-11-11T09:45:00Z.
The supervised rule labels the lower and upper training quantiles of trend strength as downtrend and uptrend (quantile 0.333333). A middle bar whose realized volatility is at or above the training 0.8 quantile is volatile. The rest are range.

## Models

BIC uses the training-sequence log likelihood. The lower BIC is the selected filter.

| states | log likelihood | parameters | BIC | converged | test agreement vs classifier | test agreement vs rule |
| ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 3 | -707696.0 | 50 | 1415994.4 | yes | 0.346 | 0.346 |
| 4 | -656313.3 | 71 | 1313482.0 | yes | 0.340 | 0.340 |

Selected model: 4 states. The supervised classifier's test accuracy against the rule is 0.999.

## 3-state HMM

Regime names come from the training means: the highest-volatility state is selloff or rally according to the sign of its mean return, the lowest-volatility state is quiet, and the remaining states are ordered by trend strength. The majority rule is the bar-by-bar label that occurs most often inside the state. Means are those training rows.

| state | regime | majority rule | rows | mean log return | mean realized vol | mean trend strength | mean log volume ratio | persistence | expected bars |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | uptrend | uptrend | 72203 | 2.303e-05 | 0.0028 | 0.0444 | -0.1887 | 0.966 | 29.8117 |
| 1 | quiet | range | 68323 | 1.636e-05 | 0.0013 | 0.0501 | -0.1724 | 0.978 | 45.6341 |
| 2 | selloff | downtrend | 30070 | -1.195e-05 | 0.0063 | -0.0183 | -0.1712 | 0.965 | 28.9012 |

Training transition matrix. Rows are the current state and columns are the next state.

| | uptrend | quiet | selloff |
| --- | ---: | ---: | ---: |
| uptrend | 0.9665 | 0.0217 | 0.0118 |
| quiet | 0.0196 | 0.9781 | 0.0023 |
| selloff | 0.0344 | 0.0001531 | 0.9654 |

Mean run length of the filtered path, in bars:

| state | regime | train | test | stationary |
| ---: | --- | ---: | ---: | ---: |
| 0 | uptrend | 19.4827 | 18.0515 | 0.416 |
| 1 | quiet | 28.6710 | 39.8915 | 0.414 |
| 2 | selloff | 19.4251 | 14.3711 | 0.169 |

Test confusion, rows are the HMM state's majority rule and columns are the supervised prediction.

| | downtrend | range | uptrend | volatile |
| --- | ---: | ---: | ---: | ---: |
| downtrend | 2357 | 51 | 1810 | 1358 |
| range | 13887 | 14560 | 14197 | 0 |
| uptrend | 9176 | 6790 | 8416 | 511 |
| volatile | 0 | 0 | 0 | 0 |

## 4-state HMM

Four states are named from the training means. The strongest positive trend is bull trending and the strongest negative trend is bear trending. Of the other two, the lower realized volatility is the low-volatility range and the higher one is the high-volatility range. The majority rule is the bar-by-bar label that occurs most often inside the state. Means are those training rows.

| state | regime | majority rule | rows | mean log return | mean realized vol | mean trend strength | mean log volume ratio | persistence | expected bars |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | bear_trending | downtrend | 22619 | -6.727e-05 | 0.0069 | -0.0597 | -0.1640 | 0.963 | 26.8028 |
| 1 | high_volatility_range | range | 54590 | 8.73e-07 | 0.0020 | 0.0321 | -0.1618 | 0.954 | 21.5651 |
| 2 | bull_trending | uptrend | 49232 | 6.619e-05 | 0.0034 | 0.0792 | -0.2287 | 0.959 | 24.1986 |
| 3 | low_volatility_range | range | 44155 | 1.442e-05 | 0.0011 | 0.0402 | -0.1527 | 0.974 | 39.1495 |

Training transition matrix. Rows are the current state and columns are the next state.

| | bear_trending | high_volatility_range | bull_trending | low_volatility_range |
| --- | ---: | ---: | ---: | ---: |
| bear_trending | 0.9627 | 0.000872 | 0.0364 | 2.071e-07 |
| high_volatility_range | 0.0035 | 0.9536 | 0.0218 | 0.0210 |
| bull_trending | 0.0112 | 0.0297 | 0.9587 | 0.0005029 |
| low_volatility_range | 0.0015 | 0.0229 | 0.0012 | 0.9745 |

Mean run length of the filtered path, in bars:

| state | regime | train | test | stationary |
| ---: | --- | ---: | ---: | ---: |
| 0 | bear_trending | 17.1616 | 11.1789 | 0.127 |
| 1 | high_volatility_range | 16.1604 | 17.0714 | 0.318 |
| 2 | bull_trending | 18.5431 | 18.1113 | 0.287 |
| 3 | low_volatility_range | 26.4560 | 30.3327 | 0.268 |

Test confusion, rows are the HMM state's majority rule and columns are the supervised prediction.

| | downtrend | range | uptrend | volatile |
| --- | ---: | ---: | ---: | ---: |
| downtrend | 1640 | 32 | 1178 | 962 |
| range | 18904 | 18260 | 18300 | 0 |
| uptrend | 4876 | 3109 | 4945 | 907 |
| volatile | 0 | 0 | 0 | 0 |

## Holdout

State probabilities on a bar are the forward filter: observations through that close. A forward-backward smooth would use later bars and is not used. The transition matrix is the one fit on the training prefix. The test agreement numbers above are computed once, after the models were fit.

## Later experiment

The Gaussian HMM duration is geometric. A hidden semi-Markov model with an explicit duration distribution is the later experiment and is not fit here.

## Swing forecast

The target is the direction of the next confirmed intermediate swing. Training rows whose label window reaches the test block are purged. The regime model adds the filtered state probabilities to the same observations. Neither model sees a smoothed probability.

Purged training rows: 43. Kept training rows: 170553. Test rows: 73109.

| model | log loss | accuracy |
| --- | ---: | ---: |
| observations | 0.5010 | 0.754 |
| observations plus filtered regime | 0.5011 | 0.754 |

The filtered regime probabilities do not lower the test log loss.
