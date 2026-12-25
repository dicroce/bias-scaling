# Final validation plan | Low-light recognition in frozen classifiers

Protocol v1, 24 December 2026. This is a prospective internal plan based on the manuscript at commit 59868ff. It is not a public preregistration. No validation results are reported here. Experiments 8A–8H remain exploratory.

## What will settle the paper?

**Primary question.** On previously unseen object identities and newly trained classifiers, does the existing hand-written rule improve recognition at 1/64 intensity while preserving daylight accuracy?

The paper makes two further distinctions. Recovery may also be available through simple input gain. A fitted channel controller may help most on its own classifier and lose that advantage on transfer. We will report both comparisons regardless of the primary outcome. The endpoint is a defensible account of what worked, even if the result narrows or overturns the draft.

## Fixed scope and sequence

1. **Development checks only.** Implement the evaluation and test it on synthetic development views and training-only CIFAR examples. Reproduce archived 8C and 8F reference counts for seed 7001 using the original checkpoints. Verify the gain identity below. No selection of settings from accuracy. Keep the ordinary train/dev sampler closed to sealed evaluation.
2. **Freeze before testing.** Commit code, settings, analysis script, dependency versions and this protocol. Train all prespecified models, save final checkpoints and batch digests, and lock the checkpoint manifest before scoring either test set. Record the commit and hashes in the run log. No best-checkpoint selection.
3. **One evaluation per panel.** Score the synthetic sealed panel and the external test panel with the locked pipelines. Produce the full result tables before interpretation. Do not use either panel to change the other study.
4. **Stop and write.** Audit the results, revise claims, package reproduction instructions and seek independent review. No follow-up experiment is triggered by a disappointing or surprising score.

The complete budget is 10 synthetic base fits, 60 matched adaptation fits and 3 CIFAR-10 base fits. The 270 cross-classifier transfers require inference only. There is no sequential stopping based on accuracy.

## A. Confirmation on unseen synthetic identities

Use teacher.json at the baseline commit, world 74. Train ten original CNNs, seeds 8101–8110 inclusive, with the 8C mixed recipe (500 AdamW updates of 32, learning rate 0.001, weight decay 0.01). Use only the established training identities. No new architecture search.

Use all 30 sealed identities per class, eight classes and eight views each, giving 240 identities and 1,920 views. Use a dedicated evaluation entry point, panel seed 8451, the development draw procedure with sealed IDs in the same class-interleaved order, and independent random textures. Change only illumination within each view. Multiply linear RGB by 1, 1/8 and 1/64 before the existing 8-bit encoding. Share all 5,760 images across seeds and methods. No filtering, replacement, added noise or exposure metadata.

### A1. Recovery and the input-gain alternative

For each original encoded tensor x, compute the 8C group-centered first-response RMS s before bias addition and a = min(1, s / 0.12). Use this same a for every matched comparison. Never recompute it on the amplified image.

| Arm | Frozen inference operation |
|---|---|
| Original | Unchanged classifier on x |
| Hand rule | Multiply the 16 first-layer biases by a |
| Input gain | Unchanged classifier on x / a, without clipping or re-encoding |
| Clipped gain | Unchanged classifier on x / a clipped to [0, 1], without re-encoding |

If a = 0, leave the input unchanged in both gain arms and report the count. Keep zero bias scale in the rule. The main gain comparator is unclipped. Clipping is a separate practical check. Neither arm uses the true exposure.

**Implementation check only.** For positive a, reciprocal gain with first GroupNorm epsilon replaced per image by epsilon / a² must reproduce the rule's first normalized output. Check in float64 on development views with absolute and relative tolerances 1e-7, including at least one a below 1. Keep ordinary epsilon in both scored gain arms. The identity in Section 2 is not an independent performance result.

### A2. What does learning add?

Use each frozen CNN as the common starting point. Fit the 8D learned scalar, 8E three-output controller, 8F wide three-output control and 8F 112-output controller with the archived initialization recipes. Add two matched alternatives.

- **Fixed channels.** Fit 112 independent sigmoid multipliers, one per convolutional bias, initialized with zero logits as in 8G. They receive no image input.
- **Supervised fine-tuning.** Update all parameters of a separate copy of the original CNN with fresh AdamW, learning rate 0.0001, weight decay 0.01. This is one fixed reference recipe. It cannot establish superiority over optimized fine-tuning.

All six fits use the identical 8D stream for that seed (seed + 10000), classification cross-entropy, 300 updates of 32 new training scenes at all three exposures, 28,800 labeled presentations per fit. Use Adam at 0.01 for controllers and constants. Only fine-tuning changes classifier weights. Use the final update. Check paired image and label digests, finite parameters and immutability of frozen weights.

### A3. Portability

For the learned scalar, ordinary three-output and 112-output controllers, evaluate all ten original pairings and all 90 ordered cross-classifier pairings per type. Each recipient supplies its own response and biases. Preserve channel order, with no calibration or alignment. Average the nine other donors within recipient, then average recipients. Keep the full matrices. Swaps share classifiers and are dependent.

## Decision rules locked before scoring

All differences are percentage points computed before rounding. Accuracy is top-1. Average views within identity, identities within class, classes equally, then classifiers equally. M denotes the equally weighted mean of the three exposure accuracies. Daylight tolerance means a drop of at most 1 point in mean daylight accuracy relative to the named comparator. The two-point margin follows the exploratory protocols and is a practical threshold.

| Question | Decision and consequence |
|---|---|
| **Primary recovery** | Hand rule minus original at 1/64 must be at least +2 and meet daylight tolerance versus original. Report the two components separately. If either fails, describe recovery as unconfirmed under the planned criterion. |
| Is bias scaling preferable to simple gain? | Require at least +2 at 1/64 versus unclipped gain and daylight tolerance versus gain. Otherwise claim no established practical advantage. Report clipped gain separately. A small gap does not establish equivalence. |
| Does image dependence help channel control? | Require channel minus 112 constants of at least +2 in M and daylight tolerance versus constants. Otherwise leave the benefit of conditioning unresolved. |
| Does output granularity help? | Require channel minus wide layer control of at least +2 in M and daylight tolerance versus wide. Also report the ordinary layer and scalar results. |
| Does it beat the fine-tuning reference? | Apply the same M and daylight margins versus the fine-tuned copy. Report the comparison even if fine-tuning wins. |
| Does the ranking reverse? | Require channel minus scalar of at least +2 in native M and scalar minus channel of at least +2 in transferred M. Otherwise report the observed changes without claiming a replicated practical reversal. |
| Is transfer useful? | For each transferred type require at least +2 in M versus original and daylight tolerance versus original. Separately report whether transferred M is within 2 points of its own native M. |

Only the first row is primary. The other comparisons are prespecified secondary checks. Do not substitute a favorable exposure, subgroup or method when a criterion fails.

## B. One external check on image content

Use the [official CIFAR-10 split](https://www.cs.toronto.edu/~kriz/cifar.html), 50,000 training and 10,000 test images. This deliberately narrow check asks whether A1 extends to photographic content with simulated dimming. It cannot validate real night photography, other architectures or the learned controller.

- Use three fresh seeds 8201–8203. Train the same CNN with ten outputs from scratch on unmodified training images, RGB divided by 255, no augmentation or dataset normalization. Run 20 epochs, shuffling each epoch with a seeded generator, batch 128 including the final partial batch, AdamW at 0.001 with weight decay 0.01 and cross-entropy. Use the final checkpoint. Report daylight accuracy for context.
- Treat RGB as sRGB. For the two dim conditions invert the sRGB transfer function, scale linear values as in A, then use the project encoder. Keep daylight bytes unchanged. Score the four A1 arms on the same test images with the original 0.12 fixed. No calibration, test-time updates or dataset substitution.
- Apply the A1 recovery and gain criteria separately. Report each seed and mean. A miss limits external support, without changing the synthetic decision. If the original classifier has little daylight skill or little loss under dimming, describe that constraint alongside the result.

## Uncertainty, audit and stopping

Publish hit counts, per-seed results, paired changes and their range, and all exposure means. For synthetic within-classifier contrasts report descriptive 95% percentile intervals from 10,000 paired bootstrap draws (NumPy default_rng seed 8452). Independently resample ten classifier seeds and 30 identities within each class with replacement, crossing those draws and keeping all views, methods and exposures together. Reuse each identity draw across seeds. Report uncertainty for both the primary dark gain and daylight change. Give the primary result one of three labels. Supported requires both lower bounds to meet the thresholds (+2 dark, −1 daylight). Below target requires either upper bound to fall below its threshold. Otherwise report inconclusive, including when point estimates pass. Report the point-estimate criterion alongside this uncertainty assessment. These are descriptive estimates, not multiple hypothesis tests.

For transfer report all recipient means and the range of the ranking contrasts when omitting each classifier in turn as both donor and recipient. Do not bootstrap swaps as independent trials. For CIFAR-10 show all three seed differences without a population claim.

Verify split disjointness, evaluation counts, identical input order, training digests and no evaluation updates. Save per-view predictions, labels, IDs, configuration, checksums, paired summaries and a deviation log. Independently recompute headline scores from predictions. Keep the development and validation tables separate. No seed replacement, extra datasets, hyperparameter sweeps or post hoc exclusions. Resume interrupted runs only with the locked settings. If a verified implementation error invalidates a score, preserve it, document the error and exposure to results, correct only that error and flag any rerun. Never describe previously inspected data as untouched.

**End of scope.** Signal tracing, activation changes, normalization interventions, channel alignment, further impairments and architecture searches belong in subsequent work. Unavailable data or a failed run must be disclosed as incomplete. Once the two panels and audit are complete, close validation regardless of outcome.
