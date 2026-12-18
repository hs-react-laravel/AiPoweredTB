# Next swing classification

Swing classifier 1.2.0 on feature spec 1.0.0.
Experiment 1.3.0-B4: 1.3.0-B4: Survival-based event probability (staged + MH hazard).

## Label

The label is the HH, HL, LH, or LL relation of the next confirmed swing when that swing confirms within the coverage horizon. The horizon is the ceiling of the chosen quantile of confirmation distances whose swing confirms inside the training prefix. A fully observed horizon with no named swing is no swing. Rows whose horizon runs past the last bar are dropped. A training row is kept only when its label end is strictly before the next block.

The classes are HH, HL, LH, LL, and No swing. An exact equal pivot is not given a higher or lower name, so those rows are left out. The first pivot on a side has no relation yet and is left out when it falls inside the horizon.

## Sample

69120 bars of BTCUSDT 15m (last 720 calendar days), from 2024-12-23T00:00:00Z to 2026-12-12T23:45:00Z.
Each scale has its own classifier. Training rows whose label window reaches the next block are purged. The test block is scored once.

## micro

entry timing. The reversal threshold is 1 ATR. The coverage horizon is 9 bars (the training-prefix 0.9 quantile of confirmation distance).

| split | rows | first | last | HH | HL | LH | LL | No swing |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| fit | 11297 | 2024-12-28T05:30:00Z | 2026-02-25T01:00:00Z | 0.243 | 0.204 | 0.206 | 0.247 | 0.101 |
| validation | 1925 | 2026-02-25T01:30:00Z | 2026-05-10T21:00:00Z | 0.241 | 0.217 | 0.217 | 0.242 | 0.084 |
| calibration | 2842 | 2026-05-11T00:00:00Z | 2026-08-26T22:30:00Z | 0.241 | 0.207 | 0.214 | 0.252 | 0.086 |
| test | 2842 | 2026-08-27T00:00:00Z | 2026-12-12T23:00:00Z | 0.252 | 0.208 | 0.204 | 0.243 | 0.093 |

Purged rows: 1 at the validation cut, 1 at the calibration cut, 2 at the test cut. Class weights are inverse frequency on the fit block, capped at 10.

Training swing-to-swing counts. Rows are the previous named relation and columns are the next one.

| | HH | HL | LH | LL |
| --- | ---: | ---: | ---: | ---: |
| HH | 0 | 1725 | 0 | 771 |
| HL | 1710 | 0 | 1030 | 0 |
| LH | 0 | 1018 | 0 | 1749 |
| LL | 785 | 0 | 1738 | 0 |

### Calibration

Temperature 1.0853 was fit on the calibration block, with the legal-transition mask inside the loss. The table is the test block, scored once with that temperature.

| | log loss | brier | ECE |
| --- | ---: | ---: | ---: |
| raw | 0.6679 | 0.3808 | 0.0289 |
| temperature | 0.6668 | 0.3798 | 0.0138 |
| temperature and mask | 0.6609 | 0.3798 | 0.0157 |

### Test

Accuracy 0.7326, balanced accuracy 0.6519, macro F1 0.6249.
Log loss 0.6609 against the transition baseline 0.8989. Skill 0.2648.

| class | precision | recall | f1 | support |
| --- | ---: | ---: | ---: | ---: |
| HH | 0.8195 | 0.7601 | 0.7887 | 717 |
| HL | 0.6819 | 0.8322 | 0.7496 | 590 |
| LH | 0.6716 | 0.8534 | 0.7517 | 580 |
| LL | 0.7861 | 0.7873 | 0.7867 | 691 |
| No swing | 0.2500 | 0.0265 | 0.0479 | 264 |

Confusion matrix, rows are the label and columns are the prediction:

| | HH | HL | LH | LL | No swing |
| --- | ---: | ---: | ---: | ---: | ---: |
| HH | 545 | 0 | 163 | 0 | 9 |
| HL | 0 | 491 | 0 | 98 | 1 |
| LH | 76 | 0 | 495 | 0 | 9 |
| LL | 0 | 145 | 0 | 544 | 2 |
| No swing | 44 | 84 | 79 | 50 | 7 |

### Extended validation metrics

- No-swing actual rate 9%, predicted 1%, ECE 0.0157.
- Confidence policy coverage: swing 65%, no_swing 0%, uncertain 35%.

| regime | rows | bal acc | no-swing recall | no-swing precision |
| --- | ---: | ---: | ---: | ---: |
| bull_trending | 2842 | 0.6519 | 0.0265 | 0.2500 |


| model | log loss | brier | accuracy | balanced accuracy | macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| classifier | 0.6609 | 0.3798 | 0.7326 | 0.6519 | 0.6249 |
| transition baseline | 0.8989 | 0.5445 | 0.5823 | 0.5127 | 0.4870 |

Share of split gain:

| feature | gain share |
| --- | ---: |
| last_direction | 0.338 |
| distance_to_same_side_pivot | 0.205 |
| micro_last_direction | 0.041 |
| active_leg_vs_previous | 0.018 |
| volume_ratio_z | 0.016 |
| active_reversal_ratio | 0.015 |
| major_active_leg_age | 0.012 |
| swing_magnitude_trend | 0.012 |
| spread_z | 0.011 |
| active_leg_velocity | 0.011 |
| atr_pct_z | 0.011 |
| support_dist | 0.010 |

## intermediate

trade management. The reversal threshold is 2.5 ATR. The coverage horizon is 47 bars (the training-prefix 0.9 quantile of confirmation distance).

| split | rows | first | last | HH | HL | LH | LL | No swing |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| fit | 2505 | 2024-12-28T14:15:00Z | 2026-02-24T04:00:00Z | 0.260 | 0.200 | 0.198 | 0.253 | 0.089 |
| validation | 449 | 2026-02-25T05:00:00Z | 2026-05-10T20:00:00Z | 0.256 | 0.220 | 0.198 | 0.249 | 0.076 |
| calibration | 652 | 2026-05-11T00:15:00Z | 2026-08-26T14:45:00Z | 0.245 | 0.198 | 0.207 | 0.252 | 0.098 |
| test | 658 | 2026-08-27T05:00:00Z | 2026-12-12T21:30:00Z | 0.207 | 0.179 | 0.229 | 0.289 | 0.096 |

Purged rows: 2 at the validation cut, 1 at the calibration cut, 1 at the test cut. Class weights are inverse frequency on the fit block, capped at 10.

Training swing-to-swing counts. Rows are the previous named relation and columns are the next one.

| | HH | HL | LH | LL |
| --- | ---: | ---: | ---: | ---: |
| HH | 0 | 368 | 0 | 184 |
| HL | 380 | 0 | 226 | 0 |
| LH | 0 | 238 | 0 | 350 |
| LL | 172 | 0 | 362 | 0 |

### Calibration

Temperature 1.1343 was fit on the calibration block, with the legal-transition mask inside the loss. The table is the test block, scored once with that temperature.

| | log loss | brier | ECE |
| --- | ---: | ---: | ---: |
| raw | 0.6251 | 0.3510 | 0.0206 |
| temperature | 0.6372 | 0.3536 | 0.0546 |
| temperature and mask | 0.6180 | 0.3525 | 0.0397 |

### Test

Accuracy 0.7614, balanced accuracy 0.6804, macro F1 0.6557.
Log loss 0.6180 against the transition baseline 0.8945. Skill 0.3091.

| class | precision | recall | f1 | support |
| --- | ---: | ---: | ---: | ---: |
| HH | 0.8030 | 0.7794 | 0.7910 | 136 |
| HL | 0.6959 | 0.8729 | 0.7744 | 118 |
| LH | 0.7268 | 0.8808 | 0.7964 | 151 |
| LL | 0.8525 | 0.8211 | 0.8365 | 190 |
| No swing | 0.2500 | 0.0476 | 0.0800 | 63 |

Confusion matrix, rows are the label and columns are the prediction:

| | HH | HL | LH | LL | No swing |
| --- | ---: | ---: | ---: | ---: | ---: |
| HH | 106 | 0 | 29 | 0 | 1 |
| HL | 0 | 103 | 0 | 13 | 2 |
| LH | 14 | 0 | 133 | 0 | 4 |
| LL | 0 | 32 | 0 | 156 | 2 |
| No swing | 12 | 13 | 21 | 14 | 3 |

### Extended validation metrics

- No-swing actual rate 10%, predicted 2%, ECE 0.0397.
- Confidence policy coverage: swing 62%, no_swing 0%, uncertain 38%.

| regime | rows | bal acc | no-swing recall | no-swing precision |
| --- | ---: | ---: | ---: | ---: |
| bull_trending | 658 | 0.6804 | 0.0476 | 0.2500 |


| model | log loss | brier | accuracy | balanced accuracy | macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| classifier | 0.6180 | 0.3525 | 0.7614 | 0.6804 | 0.6557 |
| transition baseline | 0.8945 | 0.5419 | 0.5897 | 0.5142 | 0.4876 |

Share of split gain:

| feature | gain share |
| --- | ---: |
| last_direction | 0.287 |
| intermediate_range_position | 0.191 |
| distance_to_same_side_pivot | 0.091 |
| intermediate_last_direction | 0.034 |
| resistance_dist | 0.022 |
| volume_ratio_z | 0.019 |
| swing_magnitude_trend | 0.019 |
| leg_atr | 0.013 |
| distance_major_high_atr | 0.012 |
| micro_leg_atr | 0.012 |
| active_leg_velocity | 0.012 |
| realized_vol_z | 0.012 |

## major

major trend detection. The reversal threshold is 5 ATR. The coverage horizon is 197 bars (the training-prefix 0.9 quantile of confirmation distance).

| split | rows | first | last | HH | HL | LH | LL | No swing |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| fit | 645 | 2024-12-30T04:30:00Z | 2026-02-23T19:30:00Z | 0.264 | 0.202 | 0.188 | 0.247 | 0.101 |
| validation | 104 | 2026-02-25T14:45:00Z | 2026-05-10T20:30:00Z | 0.365 | 0.221 | 0.115 | 0.202 | 0.096 |
| calibration | 164 | 2026-05-11T03:00:00Z | 2026-08-24T11:30:00Z | 0.244 | 0.183 | 0.195 | 0.250 | 0.128 |
| test | 135 | 2026-08-27T08:00:00Z | 2026-12-11T14:30:00Z | 0.230 | 0.170 | 0.230 | 0.244 | 0.126 |

Purged rows: 1 at the validation cut, 2 at the calibration cut, 1 at the test cut. Class weights are inverse frequency on the fit block, capped at 10.

Training swing-to-swing counts. Rows are the previous named relation and columns are the next one.

| | HH | HL | LH | LL |
| --- | ---: | ---: | ---: | ---: |
| HH | 0 | 93 | 0 | 50 |
| HL | 94 | 0 | 55 | 0 |
| LH | 0 | 56 | 0 | 76 |
| LL | 49 | 0 | 77 | 0 |

### Calibration

Temperature 0.9849 was fit on the calibration block, with the legal-transition mask inside the loss. The table is the test block, scored once with that temperature.

| | log loss | brier | ECE |
| --- | ---: | ---: | ---: |
| raw | 0.9274 | 0.5129 | 0.0796 |
| temperature | 0.9289 | 0.5140 | 0.0755 |
| temperature and mask | 0.8965 | 0.5163 | 0.0904 |

### Test

Accuracy 0.6444, balanced accuracy 0.6002, macro F1 0.5709.
Log loss 0.8965 against the transition baseline 0.9945. Skill 0.0986.

| class | precision | recall | f1 | support |
| --- | ---: | ---: | ---: | ---: |
| HH | 0.6970 | 0.7419 | 0.7188 | 31 |
| HL | 0.5429 | 0.8261 | 0.6552 | 23 |
| LH | 0.6774 | 0.6774 | 0.6774 | 31 |
| LL | 0.7188 | 0.6970 | 0.7077 | 33 |
| No swing | 0.2500 | 0.0588 | 0.0952 | 17 |

Confusion matrix, rows are the label and columns are the prediction:

| | HH | HL | LH | LL | No swing |
| --- | ---: | ---: | ---: | ---: | ---: |
| HH | 23 | 0 | 8 | 0 | 0 |
| HL | 0 | 19 | 0 | 3 | 1 |
| LH | 9 | 0 | 21 | 0 | 1 |
| LL | 0 | 9 | 0 | 23 | 1 |
| No swing | 1 | 7 | 2 | 6 | 1 |

### Extended validation metrics

- No-swing actual rate 13%, predicted 3%, ECE 0.0904.
- Confidence policy coverage: swing 67%, no_swing 0%, uncertain 33%.

| regime | rows | bal acc | no-swing recall | no-swing precision |
| --- | ---: | ---: | ---: | ---: |
| bull_trending | 135 | 0.6002 | 0.0588 | 0.2500 |


| model | log loss | brier | accuracy | balanced accuracy | macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| classifier | 0.8965 | 0.5163 | 0.6444 | 0.6002 | 0.5709 |
| transition baseline | 0.9945 | 0.6160 | 0.4444 | 0.4013 | 0.3729 |

Share of split gain:

| feature | gain share |
| --- | ---: |
| last_direction | 0.208 |
| distance_major_low_atr | 0.160 |
| distance_major_high_atr | 0.114 |
| distance_to_same_side_pivot | 0.108 |
| resistance_dist_z | 0.030 |
| major_last_direction | 0.026 |
| active_leg_vs_previous | 0.026 |
| intermediate_range_position | 0.018 |
| rsi_z | 0.018 |
| major_range_position | 0.015 |
| micro_confirmation_progress | 0.015 |
| intermediate_confirmation_progress | 0.014 |

## Validation gate

Positive out-of-sample probability skill relative to the conditional swing-transition baseline. Skill is 1 minus the model log loss divided by the baseline log loss.

| scale | model log loss | baseline log loss | skill |
| --- | ---: | ---: | ---: |
| micro | 0.6609 | 0.8989 | 0.2648 |
| intermediate | 0.6180 | 0.8945 | 0.3091 |
| major | 0.8965 | 0.9945 | 0.0986 |

The gate passes.

## Research validation gate (1.2.0 targets)

Initial research acceptance thresholds from `configs/swing_classifier/experiments_1_2_0_lineage.json`. No-swing improvements must meet precision and predicted-rate limits, not recall alone.

Overall: **FAIL** (24/42 checks).

| scale | group | metric | value | target | ok |
| --- | --- | --- | ---: | ---: | --- |
| micro | combined | skill | 0.2648 | 0.2800 | no |
| micro | combined | balanced_accuracy | 0.6519 | 0.6800 | no |
| micro | no_swing_quality | no_swing_recall | 0.0265 | 0.2000 | no |
| micro | no_swing_quality | no_swing_precision | 0.2500 | 0.1200 | yes |
| micro | no_swing_quality | no_swing_f1 | 0.0479 | 0.0800 | no |
| micro | no_swing_quality | predicted_no_swing_rate | 0.0099 | 0.4500 | yes |
| micro | calibration | ece | 0.0157 | 0.1400 | yes |
| micro | direction | conditional_direction_bal_acc | 1.0000 | 0.5000 | yes |
| micro | event | event_skill | -0.3550 | 0.0000 | no |
| micro | event_horizon | event_skill_h3 | 0.0513 | 0.0000 | yes |
| micro | event_horizon | pr_auc_above_prevalence_h3 | 0.6768 | 0.5308 | yes |
| micro | event_horizon | event_skill_h6 | 0.0379 | 0.0000 | yes |
| micro | event_horizon | pr_auc_above_prevalence_h6 | 0.8639 | 0.7880 | yes |
| micro | event | family_no_event_pr_auc | 0.1511 | 0.0929 | yes |
| intermediate | combined | skill | 0.3091 | 0.3000 | yes |
| intermediate | combined | balanced_accuracy | 0.6804 | 0.6800 | yes |
| intermediate | no_swing_quality | no_swing_recall | 0.0476 | 0.2000 | no |
| intermediate | no_swing_quality | no_swing_precision | 0.2500 | 0.1200 | yes |
| intermediate | no_swing_quality | no_swing_f1 | 0.0800 | 0.0800 | yes |
| intermediate | no_swing_quality | predicted_no_swing_rate | 0.0182 | 0.4500 | yes |
| intermediate | calibration | ece | 0.0397 | 0.1400 | yes |
| intermediate | direction | conditional_direction_bal_acc | 1.0000 | 0.5000 | yes |
| intermediate | event | event_skill | -0.0339 | 0.0000 | no |
| intermediate | event_horizon | event_skill_h12 | -0.0016 | 0.0000 | no |
| intermediate | event_horizon | pr_auc_above_prevalence_h12 | 0.3743 | 0.4334 | no |
| intermediate | event_horizon | event_skill_h24 | -0.0016 | 0.0000 | no |
| intermediate | event_horizon | pr_auc_above_prevalence_h24 | 0.6502 | 0.7090 | no |
| intermediate | event | family_no_event_pr_auc | 0.1902 | 0.0957 | yes |
| major | combined | skill | 0.0986 | 0.1000 | no |
| major | combined | balanced_accuracy | 0.6002 | 0.6200 | no |
| major | no_swing_quality | no_swing_recall | 0.0588 | 0.2000 | no |
| major | no_swing_quality | no_swing_precision | 0.2500 | 0.1200 | yes |
| major | no_swing_quality | no_swing_f1 | 0.0952 | 0.0800 | yes |
| major | no_swing_quality | predicted_no_swing_rate | 0.0296 | 0.4500 | yes |
| major | calibration | ece | 0.0904 | 0.1400 | yes |
| major | direction | conditional_direction_bal_acc | 1.0000 | 0.5000 | yes |
| major | event | event_skill | -0.3015 | 0.0000 | no |
| major | event_horizon | event_skill_h48 | -0.0201 | 0.0000 | no |
| major | event_horizon | pr_auc_above_prevalence_h48 | 0.3328 | 0.3534 | no |
| major | event_horizon | event_skill_h96 | -0.0124 | 0.0000 | no |
| major | event_horizon | pr_auc_above_prevalence_h96 | 0.6215 | 0.6165 | yes |
| major | event | family_no_event_pr_auc | 0.1459 | 0.1259 | yes |

## Example model output

intermediate at 2026-12-12T21:30:00Z. The last confirmed relation is HL.

| event | probability |
| --- | ---: |
| HH | 36% |
| HL | 0% |
| LH | 58% |
| LL | 0% |
| No swing | 6% |
