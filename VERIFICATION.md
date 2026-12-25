# Package verification

This is a local reproducibility check by the research assistant involved in the project. It is separate from the original validation record and from independent external peer review. The model settings, data splits and scientific comparisons were unchanged.

## What was checked

- **Offline audit.** Running `python reproduce.py --verify` on an extracted copy matched the stored correct counts and paired changes, including both panels, the descriptive bootstrap intervals, the full transfer matrices and the omission ranges.
- **Checkpoint replay.** The release loaded the stored tensors and generated synthetic and photographic inputs again. It compared the input digest, labels, identity or image indices, seed ordering, zero-response counts and every predicted class against the saved arrays. No differences were found.
- **Fresh environment.** Python 3.12.10 on Windows x64, CPU PyTorch 2.16.0+cpu and the pinned packages were installed in a separate virtual environment. Dependency checks passed. The optional download command fetched the official CIFAR-10 binary archive, matched the recorded SHA-256 and produced the same prediction arrays.
- **Automated tests.** All 13 release tests passed, including checks for changed files, mismatched scores, repeated outputs, missing data, accidental scoring and transfer direction. The numerical tables matched the archived data. Replaying seed 7001 reproduced 280 development counts. The largest first-normalization error in the float64 identity check was approximately 4.62e-14.
- **Training replay.** All 73 fits reproduced the original parameter tensors exactly, with matching training digests for all 13 seeds. Evaluating the regenerated weights reproduced every archived prediction and the full numerical report. See the [per-seed replication record](experiments/replication.json). Each synthetic seed includes one base CNN, five multiplier fits and a fine-tuned classifier. A single archive holds the seven fits for that seed. The photographic seeds each contain one classifier.

## Post hoc records

The original validation above predates the exposure comparisons. The table checker also compares Tables 7 and 8 with the post hoc JSON records and Table 9 with the captured daylight-only evaluation. The separate posthoc_exposure.py driver reruns those analyses.

## Expected outcomes

The hand-written rule gained 36.16 percentage points on synthetic shapes and 43.34 points on photographs at 1/64 intensity. The reference changes were 0.00 and -0.28 points. A positive difference indicates higher accuracy for the rule than the unchanged classifier. The [full record](results/SUMMARY.md) gives the other comparisons and limitations.

A matching rerun demonstrates computational reproducibility within the checked setup. It does not add independent evidence, verify novelty, establish real nighttime safety or guarantee bitwise agreement on other platforms. The release does not redistribute CIFAR image bytes. The renderer, public dataset identifier, deterministic inputs and saved digests allow those inputs to be checked.
