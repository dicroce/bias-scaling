# Sealed validation | 25 December 2026

Both panels were evaluated once under revision ea557cd. The independent recount of saved predictions matched on both panels. No protocol deviations were recorded. Development results are excluded.

**The primary recovery criterion was supported.** At 1/64 intensity every synthetic classifier improved. The mean gain was 36.16 percentage points (descriptive 95% paired bootstrap interval 27.23 to 45.01). Daylight accuracy was unchanged for each seed. Matched reciprocal input gain used the same per-image response statistic and achieved similar accuracy. Neither panel established the planned two-point advantage of scaling bias over gain. This comparison is not an equivalence test.

## Unseen synthetic identities

Ten classifiers, 240 identities, eight views each.

Accuracy (%) averaged across classifiers. The final column weights all three exposures equally.

| Method | Daylight | 1/8 | 1/64 | Mean |
|---|---:|---:|---:|---:|
| Original | 97.41 | 88.03 | 19.11 | 68.18 |
| Hand rule | 97.41 | 93.92 | 55.28 | 82.20 |
| Unclipped gain | 97.41 | 93.92 | 55.38 | 82.23 |
| Clipped gain | 97.41 | 93.92 | 55.43 | 82.25 |
| Learned first-layer scalar | 97.33 | 95.48 | 59.12 | 83.98 |
| Layerwise | 97.48 | 95.64 | 61.60 | 84.91 |
| Per channel | 98.59 | 98.52 | 88.36 | 95.16 |
| Wider layerwise | 97.60 | 95.58 | 60.90 | 84.69 |
| 112 constants | 96.33 | 97.59 | 81.82 | 91.92 |
| Full fine-tuning | 99.42 | 99.32 | 94.27 | 97.67 |

### Paired change from the original to the hand rule

| Seed | Daylight (points) | 1/64 (points) |
|---|---:|---:|
| 8101 | +0.00 | +34.58 |
| 8102 | +0.00 | +28.96 |
| 8103 | +0.00 | +33.02 |
| 8104 | +0.00 | +43.33 |
| 8105 | +0.00 | +15.89 |
| 8106 | +0.00 | +46.88 |
| 8107 | +0.00 | +50.57 |
| 8108 | +0.00 | +11.15 |
| 8109 | +0.00 | +60.57 |
| 8110 | +0.00 | +36.67 |

No zero-response fallbacks were needed.

### Planned synthetic contrasts

All differences are percentage points from unrounded scores. Intervals use 10,000 crossed resamples of seeds and within-class identities. The practical criterion required at least two points of improvement and at most one point of daylight loss.

| Contrast | Endpoint | Change | Descriptive 95% interval | Daylight change | Criterion |
|---|---|---:|---:|---:|---|
| Hand rule minus Original | 1/64 | +36.16 | +27.23 to +45.01 | +0.00 | Met |
| Hand rule minus Unclipped gain | 1/64 | -0.10 | -0.24 to +0.02 | +0.00 | Missed |
| Per channel minus 112 constants | Mean | +3.24 | +2.55 to +4.03 | +2.26 | Met |
| Per channel minus Wider layerwise | Mean | +10.47 | +7.15 to +14.05 | +0.99 | Met |
| Per channel minus Full fine-tuning | Mean | -2.51 | -3.39 to -1.74 | -0.82 | Missed |

The trained channel controller improved on constant and layerwise control. Updating the whole classifier with the same labeled presentations achieved higher accuracy than channel control under the single prescribed fine-tuning recipe.

### Transfer across classifiers

Each recipient used its own filters and biases. The nine other donors were averaged within recipient. The 90 directed swaps per method share classifiers.

| Method | Own mean (%) | Transfer mean (%) | Change (points) | Transfer at 1/64 (%) | Useful | Retained |
|---|---:|---:|---:|---:|---|---|
| Learned first-layer scalar | 83.98 | 81.26 | -2.72 | 52.60 | Yes | No |
| Layerwise | 84.91 | 80.88 | -4.03 | 51.83 | Yes | No |
| Per channel | 95.16 | 65.42 | -29.74 | 29.39 | No | No |

Useful transfer requires the practical criterion versus the original. Retention permits a mean drop of at most two points from the original pairing. Channel control led the scalar by 11.18 points on the original pairings. After transfer the scalar led by 15.84 points. Omitting each classifier in turn left both margins above two points (10.10 to 11.83 and 14.45 to 17.24). Direct swaps cannot identify the cause of the reversal.

## CIFAR-10 with simulated dimming

Three classifiers, 10,000 test photographs. The dim versions were generated from the same photographs. No real low-light captures were tested.

Accuracy (%) averaged across classifiers. The final column weights all three exposures equally.

| Method | Daylight | 1/8 | 1/64 | Mean |
|---|---:|---:|---:|---:|
| Original | 65.54 | 42.03 | 15.07 | 40.88 |
| Hand rule | 65.27 | 63.19 | 58.41 | 62.29 |
| Unclipped gain | 65.27 | 63.18 | 58.42 | 62.29 |
| Clipped gain | 65.29 | 63.16 | 58.49 | 62.31 |

### Paired change from the original to the hand rule

| Seed | Daylight (points) | 1/64 (points) |
|---|---:|---:|
| 8201 | -0.35 | +41.61 |
| 8202 | -0.48 | +45.80 |
| 8203 | +0.00 | +42.62 |

No zero-response fallbacks were needed.

The 43.34-point mean recovery and 0.28-point daylight cost met the external criteria. The three seed differences are descriptive. They do not establish a population effect.

## Record

The full machine-readable results include counts, intervals, per-seed changes and transfer matrices. The lock and prediction checksums identify the files used for the analysis. All planned evaluations and the audit are complete. The validation stopping rule applies.
