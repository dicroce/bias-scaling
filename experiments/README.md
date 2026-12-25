# Reading the study

## Provenance and scope

The [internal validation plan](FINAL_VALIDATION.md) was recorded before fitting. The original Git history remains in the research workspace. These identifiers refer to that history, not to commits in this standalone release.

| Record | Original revision | What is bundled |
|---|---|---|
| Prospective plan | c90a08b | Protocol bytes matched to the training lock |
| Validation | ea557cd1bd012b5d371d55c21c5cbdf88093fefb | Original teach package, teacher.json and dependency pins |
| Original paper | d71ba6be9a61644e08495e9e139693f1487c0013 | Manuscript, PDF, illustrations and evidence for Experiments 8–8H |

The current manuscript revises that draft following review. Section 9 and the multiplier counts in Section 6 are post hoc. The release adds a standalone driver, package tests, and a temporary-directory development replay. The table checker resolves files relative to the paper directory. The training, rendering, model, prediction and numerical analysis functions are the original source. The standalone driver calls them directly and writes independent output directories instead of using the original Git-bound research workflow. It verifies files against SHA256SUMS before work begins. Checksums detect changes against this copy of the manifest. They do not authenticate the origin of a download.

The [original lock](../results/locked.json) stores the shared research configuration. Its legacy config.seeds and config.panel fields are defaults used by other experiments. For the final evaluation, the explicit seed lists in validation.py and panel seed 8451 in validation_run.py take precedence. The saved prediction arrays also identify the actual seeds used.

## Methods and denominators

| Original paper | Records | Units |
|---|---|---|
| Sections 1–5 and Appendix A | [Development evidence](../paper/evidence/) | Exploratory panels reused while developing the method |
| Section 6 and Table 3 | original, rule, gain, clipped | Ten synthetic classifiers or three CIFAR-10 classifiers |
| Section 7 and Tables 4–5 | single, triple, wide, static, channel, tuned | Six matched fits for each synthetic classifier |
| Section 8 and Table 6 | pairs_single, pairs_triple, pairs_channel | Ten original and 90 directed transfers per design |
| Figures 1 and 7 | Held-out transfer means and individual recipients | Equal weights for each recipient and exposure |

The synthetic panel contains 240 previously unseen identities with eight views each. Each view appears at reference intensity, 1/8 and 1/64. The external panel uses 10,000 CIFAR-10 test images at the same three intensities. Reference CIFAR bytes are unchanged. Dimming acts on decoded linear RGB. All methods and seeds use identical panel ordering.

Within each synthetic seed, the 112 constants, four learned controller designs and full fine-tuning use the same 300 batches of 96 labeled examples. The 112 constants are fitted per classifier and fixed across images. The per-channel controller uses 1,024 parameters to produce 112 multipliers from one number per image. No classifier labels are used at test time.

## File format

Each of the ten synthetic checkpoints bundles the original CNN, fitted controller states and fine-tuned copy. The three photographic checkpoints contain only the CNN. The separate development folder contains the two original seed-7001 networks. The release loads PyTorch states with weights_only=True and NumPy arrays with allow_pickle=False.

The [synthetic](../results/synthetic/) and [photo](../results/photo/) prediction archives store seeds, labels, IDs, the ordered input digest, zero-response counts, and predicted class indices. Ordinary predictions use axes (classifier, exposure, view). Transfer arrays use (recipient, donor, exposure, view). Their diagonal reproduces the original pairings. IDs are synthetic identity numbers or the zero-based CIFAR test position.

Accuracy is expressed in percent. Contrasts use percentage points before rounding, ordered as reference, 1/8, 1/64 and equal-exposure mean. Lower and upper rows are descriptive percentile limits. The primary bootstrap resamples classifiers and identities within class, retaining all paired views. Transfer omission ranges drop one classifier from both axes. The 90 transfers per method share participants. See the protocol for the primary and secondary decision rules.

## Interpreting replication files

Each new output folder contains the environment, per-panel predictions, a summary and a differences file on completion. An empty differences object means all compared arrays agree. A training run additionally writes replica.json and its own checkpoints. The identical_parameters field compares tensor values rather than serialized file bytes. A fresh run may differ across hardware. Preserve the observed files instead of changing the reference evidence.

The original experiment commands and their safeguards remain in the source for inspection. Replicating the work here does not reopen the original research run or add training seeds to its statistical analysis. The historical curriculum project preceding Experiment 8 is outside the scope of this release.

## Post hoc evidence

The reviewer suggested brightening images below a training mean in linear light and supplied two scripts. The standalone [replay](../posthoc_exposure.py) implements the comparisons without requiring those files. Synthetic targets use the daylight portions of 20 batches from stream 18101. Photograph targets use all 50,000 training images. Both pipelines floor the denominator at 1e-8, restrict gain to at least one and clip before returning floating-point pixels. Encoded mean matching skips decoding and re-encoding. The shape intervals repeat the original paired bootstrap.

Table 9 uses the archived three-exposure models and fresh daylight-only fits on the same 300 batches of underlying scenes. Dropping the dim versions reduces the batch size from 96 to 32. The replay uses two CPU threads for this check. Each output row stores counts in Table 9 order, with axes for classifier, method, correction off/on and reference/1/64. The original reviewer log also records a single diagnostic refit of a three-exposure model. That refit was excluded from the table.

The locked study summary and checksums retain their original values. The new records provide no independent test set or public preregistration.
