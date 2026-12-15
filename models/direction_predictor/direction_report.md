# SmartBS Direction Predictor

Predictor 1.0.0 on feature spec 1.0.0.

## Protocol

243744 bars of BTCUSDT 15m, from 2019-12-31T00:00:00Z to 2026-12-12T23:45:00Z.
The forecast is the ATR-scaled forward close at 4, 8, 16, 32, 64 candles. Direction probabilities, the return, quantiles Q10 Q50 Q90, and the volatility forecast are one location-scale distribution per horizon. Filtered regime probabilities are the current market condition. The reference condition left out of the ridge is `p_low_volatility_range`.
Each ridge penalty and the training-mean baseline are fit on the purged training block. The retained forecast is the lowest validation MAE. A tie keeps the constant, then the shorter-horizon volatility scale, then the heavier penalty. The temporal CNN is scored on the same validation rows and is left out of that choice, the ridge, and the position.
Round-trip execution cost is 11.00 bps before funding (spread 1, commission 4 each side, slippage 1 each side). The cost multiple is precommitted at 1. Hurdles evaluated: 1. The validation book is deployed when it has at least 30 trades and either the mean net per trade exceeds one round trip or the block-bootstrap lower bound is positive. Otherwise the position is flat. Entries are non-overlapping. The test block is scored once.

## Deployment

Horizons deployed: 32. Test net sum of the deployed books is -0.161592. Scoring every horizon once at the precommitted multiple, including books the validation gate withheld, sums to -0.615757.

## Horizon 4

Train rows 170107. Validation rows 36558. Test rows 36558. The purge drops 4 training bars and 4 validation bars whose labels reach the next block. Return model constant, validation MAE 1.0133. Volatility model ridge 1, validation MAE 0.6740. Probability scale 1. Cost multiple flat.

| candidate | penalty | validation MAE | role |
| --- | ---: | ---: | --- |
| constant |  | 1.0133 | eligible |
| ridge | 0.1 | 1.0144 | eligible |
| ridge | 1 | 1.0139 | eligible |
| ridge | 10 | 1.0135 | eligible |
| ridge | 100 | 1.0133 | eligible |
| tcn |  | 1.0144 | supporting |

| volatility candidate | penalty | validation MAE |
| --- | ---: | ---: |
| constant |  | 0.6774 |
| ridge | 0.1 | 0.6740 |
| ridge | 1 | 0.6740 |
| ridge | 10 | 0.6764 |
| ridge | 100 | 0.6773 |

Test MAE 1.0229. Constant MAE 1.0229. Supporting TCN MAE 1.0235. Volatility MAE 0.7024.
Log loss 1.0954. Brier 0.6645. Balanced accuracy 0.3384.
Pinball Q10 0.2702, Q50 0.5114, Q90 0.2595.

| model | decisions | trades | hit rate | gross sum | net sum |
| --- | ---: | ---: | ---: | ---: | ---: |
| direction | 9140 | 0 |  | 0.000000 | 0.000000 |
| precommitted | 9140 | 0 |  | 0.000000 | 0.000000 |
| constant | 9140 | 0 |  | 0.000000 | 0.000000 |
| tcn | 9140 | 16 | 0.3125 | -0.035162 | -0.052662 |
| flat | 9140 | 0 |  | 0.000000 | 0.000000 |

Largest return weights:

| feature | weight |
| --- | ---: |
| intercept | 0.0208 |

Validation trades 0. Deployed: no.

## Horizon 8

Train rows 170103. Validation rows 36554. Test rows 36554. The purge drops 8 training bars and 8 validation bars whose labels reach the next block. Return model constant, validation MAE 1.4639. Volatility model scaled, validation MAE 0.9908. Probability scale 1. Cost multiple flat.

| candidate | penalty | validation MAE | role |
| --- | ---: | ---: | --- |
| constant |  | 1.4639 | eligible |
| ridge | 0.1 | 1.4663 | eligible |
| ridge | 1 | 1.4653 | eligible |
| ridge | 10 | 1.4643 | eligible |
| ridge | 100 | 1.4640 | eligible |
| tcn |  | 1.4686 | supporting |

| volatility candidate | penalty | validation MAE |
| --- | ---: | ---: |
| constant |  | 1.0010 |
| ridge | 0.1 | 0.9975 |
| ridge | 1 | 0.9969 |
| ridge | 10 | 0.9998 |
| ridge | 100 | 1.0009 |
| scaled |  | 0.9908 |

Test MAE 1.4793. Constant MAE 1.4793. Supporting TCN MAE 1.4810. Volatility MAE 1.0340.
Log loss 1.0874. Brier 0.6595. Balanced accuracy 0.3335.
Pinball Q10 0.4006, Q50 0.7396, Q90 0.3809.

| model | decisions | trades | hit rate | gross sum | net sum |
| --- | ---: | ---: | ---: | ---: | ---: |
| direction | 4570 | 0 |  | 0.000000 | 0.000000 |
| precommitted | 4570 | 0 |  | 0.000000 | 0.000000 |
| constant | 4570 | 0 |  | 0.000000 | 0.000000 |
| tcn | 4570 | 95 | 0.5158 | 0.057409 | -0.046691 |
| flat | 4570 | 0 |  | 0.000000 | 0.000000 |

Largest return weights:

| feature | weight |
| --- | ---: |
| intercept | 0.0415 |

Validation trades 0. Deployed: no.

## Horizon 16

Train rows 170095. Validation rows 36546. Test rows 36546. The purge drops 16 training bars and 16 validation bars whose labels reach the next block. Return model constant, validation MAE 2.1387. Volatility model scaled, validation MAE 1.4816. Probability scale 1. Cost multiple flat.

| candidate | penalty | validation MAE | role |
| --- | ---: | ---: | --- |
| constant |  | 2.1387 | eligible |
| ridge | 0.1 | 2.1445 | eligible |
| ridge | 1 | 2.1421 | eligible |
| ridge | 10 | 2.1396 | eligible |
| ridge | 100 | 2.1388 | eligible |

| volatility candidate | penalty | validation MAE |
| --- | ---: | ---: |
| constant |  | 1.5114 |
| ridge | 0.1 | 1.5121 |
| ridge | 1 | 1.5068 |
| ridge | 10 | 1.5091 |
| ridge | 100 | 1.5110 |
| scaled |  | 1.4816 |

Test MAE 2.1756. Constant MAE 2.1756. This horizon has no TCN head. Volatility MAE 1.5468.
Log loss 1.0523. Brier 0.6387. Balanced accuracy 0.3333.
Pinball Q10 0.6036, Q50 1.0875, Q90 0.5682.

| model | decisions | trades | hit rate | gross sum | net sum |
| --- | ---: | ---: | ---: | ---: | ---: |
| direction | 2285 | 0 |  | 0.000000 | 0.000000 |
| precommitted | 2285 | 11 | 0.3636 | -0.133722 | -0.146422 |
| constant | 2285 | 11 | 0.3636 | -0.133722 | -0.146422 |
| tcn |  |  |  |  |  |
| flat | 2285 | 0 |  | 0.000000 | 0.000000 |

Largest return weights:

| feature | weight |
| --- | ---: |
| intercept | 0.0835 |

Validation trades 4. Net per trade -0.000351. Bootstrap lower bound -0.000351. Deployed: no.

## Horizon 32

Train rows 170079. Validation rows 36530. Test rows 36530. The purge drops 32 training bars and 32 validation bars whose labels reach the next block. Return model constant, validation MAE 3.1916. Volatility model scaled, validation MAE 2.2010. Probability scale 1. Cost multiple 1.

| candidate | penalty | validation MAE | role |
| --- | ---: | ---: | --- |
| constant |  | 3.1916 | eligible |
| ridge | 0.1 | 3.2050 | eligible |
| ridge | 1 | 3.1989 | eligible |
| ridge | 10 | 3.1932 | eligible |
| ridge | 100 | 3.1918 | eligible |

| volatility candidate | penalty | validation MAE |
| --- | ---: | ---: |
| constant |  | 2.2699 |
| ridge | 0.1 | 2.2704 |
| ridge | 1 | 2.2598 |
| ridge | 10 | 2.2648 |
| ridge | 100 | 2.2692 |
| scaled |  | 2.2010 |

Test MAE 3.1948. Constant MAE 3.1948. This horizon has no TCN head. Volatility MAE 2.2667.
Log loss 1.0044. Brier 0.6127. Balanced accuracy 0.3333.
Pinball Q10 0.8801, Q50 1.5955, Q90 0.8341.

| model | decisions | trades | hit rate | gross sum | net sum |
| --- | ---: | ---: | ---: | ---: | ---: |
| direction | 1142 | 55 | 0.4909 | -0.095592 | -0.161592 |
| precommitted | 1142 | 55 | 0.4909 | -0.095592 | -0.161592 |
| constant | 1142 | 55 | 0.4909 | -0.095592 | -0.161592 |
| tcn |  |  |  |  |  |
| flat | 1142 | 0 |  | 0.000000 | 0.000000 |

Largest return weights:

| feature | weight |
| --- | ---: |
| intercept | 0.1756 |

Validation trades 73. Net per trade 0.002101. Bootstrap lower bound -0.001952. Deployed: yes.

## Horizon 64

Train rows 170047. Validation rows 36498. Test rows 36498. The purge drops 64 training bars and 64 validation bars whose labels reach the next block. Return model constant, validation MAE 4.7148. Volatility model scaled, validation MAE 3.2216. Probability scale 1. Cost multiple flat.

| candidate | penalty | validation MAE | role |
| --- | ---: | ---: | --- |
| constant |  | 4.7148 | eligible |
| ridge | 0.1 | 4.7376 | eligible |
| ridge | 1 | 4.7284 | eligible |
| ridge | 10 | 4.7183 | eligible |
| ridge | 100 | 4.7152 | eligible |

| volatility candidate | penalty | validation MAE |
| --- | ---: | ---: |
| constant |  | 3.3664 |
| ridge | 0.1 | 3.3791 |
| ridge | 1 | 3.3520 |
| ridge | 10 | 3.3571 |
| ridge | 100 | 3.3651 |
| scaled |  | 3.2216 |

Test MAE 4.7137. Constant MAE 4.7137. This horizon has no TCN head. Volatility MAE 3.2543.
Log loss 0.9430. Brier 0.5830. Balanced accuracy 0.3333.
Pinball Q10 1.2485, Q50 2.3512, Q90 1.2257.

| model | decisions | trades | hit rate | gross sum | net sum |
| --- | ---: | ---: | ---: | ---: | ---: |
| direction | 571 | 0 |  | 0.000000 | 0.000000 |
| precommitted | 571 | 238 | 0.5210 | 0.001657 | -0.307743 |
| constant | 571 | 238 | 0.5210 | 0.001657 | -0.307743 |
| tcn |  |  |  |  |  |
| flat | 571 | 0 |  | 0.000000 | 0.000000 |

Largest return weights:

| feature | weight |
| --- | ---: |
| intercept | 0.3511 |

Validation trades 250. Net per trade -0.000952. Bootstrap lower bound -0.002771. Deployed: no.

