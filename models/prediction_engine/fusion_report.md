# SmartBS Prediction Engine

Engine 1.0.0.

## Protocol

243744 bars of BTCUSDT 15m, from 2019-12-31T00:00:00Z to 2026-12-12T23:45:00Z.
Component models stay as they were trained. The blend is a ridge from their point-in-time outputs to the ATR-scaled forward return. Coefficients are fit on the earlier part of the validation block. The penalty and the cost hurdle are chosen on the later part (36471 validation bars in total). The purge drops 8 training bars and 8 validation bars whose labels reach the next block. The test block is scored once.
Round-trip execution cost is 11.00 bps before funding (spread 1, commission 4 each side, slippage 1 each side). A position is taken only when the expected ATR return exceeds the chosen multiple of that cost. Entries are non-overlapping. `flat` takes no position.

## Gate

Best individual baseline on test net return: `tcn_classification` at 0.000000. Ensemble net sum is -0.224007. Incremental value: no.

## Horizon 1

Fit rows 25528. Hurdle rows 10942. Ensemble residual standard deviation 0.7030. Penalty 0.1. Cost multiple flat.

| model | decisions | trades | hit rate | gross sum | net sum | net mean | MAE | log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ensemble | 36480 | 0 |  | 0.000000 | 0.000000 | 0.000000 | 0.5024 | 0.9346 |
| gaussian | 36480 | 1 | 0.0000 | -0.003944 | -0.005044 | -0.000000 | 0.5024 | 0.9345 |
| tcn_classification | 36480 | 0 |  | 0.000000 | 0.000000 | 0.000000 | 0.5024 | 0.9345 |
| tcn_return | 36480 | 0 |  | 0.000000 | 0.000000 | 0.000000 | 0.5026 | 0.9346 |
| trend | 36480 | 0 |  | 0.000000 | 0.000000 | 0.000000 | 0.5026 | 0.9346 |
| regime | 36480 | 0 |  | 0.000000 | 0.000000 | 0.000000 | 0.5027 | 0.9347 |
| flat | 36480 | 0 |  | 0.000000 | 0.000000 | 0.000000 |  |  |

Largest ensemble weights:

| feature | weight |
| --- | ---: |
| r_mean_x_drift | 0.0096 |
| r_mean_x_quiet | 0.0094 |
| g_edge_x_quiet | 0.0058 |
| g_edge_x_drift | 0.0051 |
| r_mean | -0.0046 |
| c_edge_x_quiet | 0.0046 |
| p_drift | 0.0040 |
| trend_edge_x_quiet | 0.0039 |

## Horizon 4

Fit rows 25525. Hurdle rows 10942. Ensemble residual standard deviation 1.4206. Penalty 1. Cost multiple 0.5.

| model | decisions | trades | hit rate | gross sum | net sum | net mean | MAE | log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ensemble | 9120 | 89 | 0.5281 | -0.124707 | -0.224007 | -0.000025 | 1.0237 | 1.1152 |
| gaussian | 9120 | 0 |  | 0.000000 | 0.000000 | 0.000000 | 1.0232 | 1.1149 |
| tcn_classification | 9120 | 0 |  | 0.000000 | 0.000000 | 0.000000 | 1.0230 | 1.1148 |
| tcn_return | 9120 | 0 |  | 0.000000 | 0.000000 | 0.000000 | 1.0231 | 1.1148 |
| trend | 9120 | 0 |  | 0.000000 | 0.000000 | 0.000000 | 1.0231 | 1.1148 |
| regime | 9120 | 23 | 0.4783 | 0.076668 | 0.051168 | 0.000006 | 1.0233 | 1.1149 |
| flat | 9120 | 0 |  | 0.000000 | 0.000000 | 0.000000 |  |  |

Largest ensemble weights:

| feature | weight |
| --- | ---: |
| r_mean_x_drift | 0.0149 |
| intercept | 0.0109 |
| c_edge_x_drift | 0.0094 |
| g_down | 0.0073 |
| g_edge_x_drift | 0.0064 |
| p_selloff | 0.0062 |
| c_edge_x_quiet | -0.0053 |
| r_mean_x_selloff | -0.0052 |

## Horizon 8

Fit rows 25521. Hurdle rows 10942. Ensemble residual standard deviation 2.0756. Penalty 0.1. Cost multiple flat.

| model | decisions | trades | hit rate | gross sum | net sum | net mean | MAE | log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ensemble | 4560 | 0 |  | 0.000000 | 0.000000 | 0.000000 | 1.4821 | 1.1069 |
| gaussian | 4560 | 0 |  | 0.000000 | 0.000000 | 0.000000 | 1.4799 | 1.1062 |
| tcn_classification | 4560 | 0 |  | 0.000000 | 0.000000 | 0.000000 | 1.4800 | 1.1062 |
| tcn_return | 4560 | 0 |  | 0.000000 | 0.000000 | 0.000000 | 1.4801 | 1.1062 |
| trend | 4560 | 0 |  | 0.000000 | 0.000000 | 0.000000 | 1.4798 | 1.1061 |
| regime | 4560 | 130 | 0.4538 | -0.217505 | -0.363305 | -0.000080 | 1.4809 | 1.1066 |
| flat | 4560 | 0 |  | 0.000000 | 0.000000 | 0.000000 |  |  |

Largest ensemble weights:

| feature | weight |
| --- | ---: |
| r_mean_x_drift | 0.0434 |
| r_mean | -0.0429 |
| p_drift | 0.0297 |
| g_edge_x_selloff | -0.0255 |
| intercept | 0.0248 |
| c_edge_x_quiet | -0.0215 |
| c_edge_x_drift | 0.0175 |
| trend_edge_x_quiet | -0.0171 |

