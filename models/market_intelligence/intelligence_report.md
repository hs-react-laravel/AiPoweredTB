# SmartBS Market Intelligence v1

Selector 1.0.0.

## Eligible families

Flat is no-trade. It is eligible in every regime, and it is the conservative fallback when the filtered posterior is uncertain or the trailing evidence disagrees with the family.

| regime | primary family | eligible |
| --- | --- | --- |
| uptrend | trend | flat, trend |
| downtrend | trend | flat, trend |
| rally | trend | flat, trend |
| selloff | trend | flat, trend |
| quiet | reversion | flat, reversion |
| range | reversion | flat, reversion |
| drift | reversion | flat, reversion |
| fade | reversion | flat, reversion |
| volatile | flat | flat |

## Gates

A ready bar stands aside when confidence is below 0.55, when normalized entropy is above 0.8, or when the summed probability of the chosen family is below 0.5. Reversion also requires a trailing trend strength of at least 0.25 in absolute value. Trend requires the regime's direction to agree with the sign of that trailing strength.

## Sample

243709 labeled bars of BTCUSDT 15m, from 2019-12-31T05:00:00Z to 2026-12-12T23:45:00Z.
The learned router fits on 145006 bars, early-stops on 25590 bars, and the test block is 73113 bars from 2024-11-11T09:45:00Z.

The learned label is the family of the training-quantile rule on trailing trend strength and realized volatility. The booster does not see that trend strength, that volatility, or any later trade return.

## Fixed and learned routes

Agreement is the share of test bars whose emitted family matches the rule family. The majority baseline predicts the most common training family on every test bar. `fixed_primary` is the eligibility map with the confidence gates off. Raw learned calls are the booster's argmax before those gates.

| route | agreement vs rule family | fallback share | trend share | reversion share | flat share |
| --- | ---: | ---: | ---: | ---: | ---: |
| fixed | 0.1807 | 0.2925 | 0.1244 | 0.5831 | 0.2925 |
| fixed_primary | 0.4228 | 0.0000 | 0.2414 | 0.7586 | 0.0000 |
| learned | 0.4489 | 0.2309 | 0.2857 | 0.3987 | 0.3156 |
| learned_raw | 0.5673 | 0.0000 | 0.3972 | 0.5142 | 0.0886 |
| agree | 0.0971 | 0.7410 | 0.0257 | 0.2333 | 0.7410 |
| majority_family | 0.6816 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |

Learned booster iteration 200. Test log loss 0.7133.

The learned route agrees with the rule family on 44.9% of test bars and the fixed route on 18.1%. The training-majority family agrees on 68.2%.

Mean run length of the fixed family, in bars:

| family | train | test |
| --- | ---: | ---: |
| trend | 6.6423 | 6.5715 |
| reversion | 5.4440 | 6.2736 |
| flat | 3.3324 | 2.7592 |

Fixed-family persistence is 0.783 on the training prefix and 0.782 on the test block.

## Proxy utility

Horizon 16 bars. The position is the sign of trailing trend strength for a trend route and the opposite sign for a reversion route. Flat scores zero. These means were computed after the routes were fixed.

| policy | bars | active fraction | mean utility | active mean utility | selection skill |
| --- | ---: | ---: | ---: | ---: | ---: |
| fixed | 73097 | 0.7075 | 1.120e-05 | 1.583e-05 | 0.5159 |
| learned | 73097 | 0.6844 | 6.422e-05 | 9.383e-05 | 0.5001 |
| agree | 73097 | 0.2590 | 2.577e-05 | 9.950e-05 | 0.5173 |
| always_trend | 73097 | 0.9999 | -2.260e-05 | -2.260e-05 | 0.4807 |
| always_reversion | 73097 | 0.9999 | 2.260e-05 | 2.260e-05 | 0.5193 |
| always_flat | 73097 | 0.0000 | 0.000e+00 |  |  |

Best constant policy is always_reversion at 2.260e-05. The paired edge is the route's bar utility minus that constant. It clears the constant when the mean edge exceeds two standard errors.

- fixed: -1.140e-05 (se 4.316e-05, within two standard errors)
- learned: 4.162e-05 (se 4.379e-05, within two standard errors)
- agree: 3.172e-06 (se 3.546e-05, within two standard errors)

## Validation gate M2

Trend and regime models need to beat their simple held-out baselines, or a routed proxy needs to clear every constant family by two standard errors. Regime names need to stay interpretable and persistent. Routing uses no future trade outcome.

| check | result |
| --- | --- |
| routing uses future trade outcomes | no |
| trend model beats EMA and ribbon rules | yes |
| regime classifier beats the training-majority rule | yes |
| regime state mappings are stable | yes |
| routing utility clears constant policies by two standard errors | no |
| gate | pass |

## Holdout

State probabilities and trend-model probabilities on a bar use only information through that close. The learned router is fit on the training prefix. Its validation tail is the last part of that prefix. The test agreement and the proxy utility are computed once, after that fit. Routing does not use future trade outcomes.
