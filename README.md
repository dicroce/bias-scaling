# Bias scaling and exposure normalization in frozen image classifiers

Tony Thomas Di Croce

[Paper (PDF)](paper/PAPER.pdf) · [Editable manuscript](paper/PAPER.md) · [Held-out results](results/SUMMARY.md) · [Prospective protocol](experiments/FINAL_VALIDATION.md)

How much of a trained classifier has to change when the image dims? This research package lets a reader check the reported numbers, reproduce the predictions from saved weights, or retrain the models from scratch. It covers the full held-out comparison and the development evidence used in the paper. The planned validation and subsequent post hoc analyses are reported separately.

## Main findings

At 1/64 intensity the hand-written rule raised top-1 accuracy on synthetic shapes from 19.11% to 55.28%. On digitally dimmed CIFAR-10 photographs, it raised accuracy from 15.07% to 58.41%. Matched input amplification gave similar accuracy. These are simulated changes to linear light. No real night-driving performance was measured.

On shapes, fitting 112 fixed multipliers gave 81.82% at 1/64. Choosing the multipliers per image gave 88.36%, and full fine-tuning reached 94.27%. We did not train channel controllers on CIFAR-10.

**Post hoc comparison.** On the same test images, one-sided linear-light mean matching reached 93.17% on shapes and 63.40% on photographs at 1/64. It lost 1.02 percentage points on unmodified photographs relative to the original classifier. On shapes its advantage over the channel controller was clearest at 1/64. The interval for the difference averaged over three exposures included zero. [Section 9](paper/PAPER.md) also examines daylight-only adaptation and combined corrections.

## Start here

Extract the whole release or clone the repository. Run commands in the root directory. Git history, a GPU and the original research checkout are unnecessary. Use 64-bit Python 3.12. The reference environment is Windows x64, Python 3.12.10 and PyTorch 2.16.0+cpu. [The lock](results/locked.json) records the exact versions.

~~~powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --index-url https://download.pytorch.org/whl/cpu --no-deps torch==2.16.0+cpu
python -m pip install -r requirements.txt
python -m pip check
python reproduce.py --verify
~~~

If activation is unavailable, use the environment's Python executable directly. The numerical audit requires the installed dependencies, but no dataset or network connection. It checks package hashes, recounts correct predictions from saved labels and classes, and recomputes the paired comparisons, 10,000 bootstrap draws and transfer summaries. It reads the reference files without writing to them. A successful run ends with “Both panels match the archived analysis.”

## Three levels of reproduction

| Command | Inputs | What a successful run establishes |
|---|---|---|
| `python reproduce.py --verify` | Bundled predictions | Counts, comparisons and uncertainty estimates agree with the report. |
| `python reproduce.py --evaluate` | Bundled weights and CIFAR-10 | The reconstructed input digests and every class prediction match, including controller swaps. |
| `python reproduce.py --train` | Protocol seeds and CIFAR-10 | Fresh training streams match the archived digests. The new weights are evaluated and compared with the archived predictions. |

For the last two commands, put the [official CIFAR-10 binary archive](https://www.cs.toronto.edu/~kriz/cifar.html) at `data/cifar-10-binary.tar.gz` without extracting it. The Python and MATLAB archives have different formats. Alternatively, use either of these options.

~~~sh
python reproduce.py --evaluate --download
python reproduce.py --train --cifar /path/to/cifar-10-binary.tar.gz
~~~

The optional download uses the University of Toronto host and checks SHA-256 against the recorded archive digest. No CIFAR images are included. Training fits ten synthetic classifiers and six adaptations apiece, then three CIFAR-10 classifiers. It evaluates the regenerated weights automatically. The original and replica runs use four CPU threads. Expect minutes for scoring and longer for training. Keep the process running until both panels finish.

Every evaluation or training invocation reserves a fresh directory under `replications/`. It never resumes or overwrites another run. A training run also records whether every weight tensor matched for each seed. Tensor equality is a separate diagnostic. The success criterion for scoring is exact agreement of the saved arrays and summary agreement to within 1e-9 for floating-point values. Different libraries or processors can produce different results. Keep any mismatch report alongside the environment file. A replication is a check of the fixed study and supplies no additional independent evidence.

## Reproduce the post hoc comparisons

These analyses reuse the original test images and are outside the locked protocol. They write fresh outputs under replications and leave the original validation files unchanged.

~~~sh
python posthoc_exposure.py --panel synthetic
python posthoc_exposure.py --panel photo --download
python posthoc_exposure.py --panel daylight
~~~

The first two commands recompute the [shape](paper/evidence/posthoc/synthetic.json) and [photograph](paper/evidence/posthoc/photo.json) summaries and check them against the stored values. With no panel option the script runs both. The photo check accepts the same CIFAR archive options as the original driver. The daylight check fits ten sets of adaptations on daylight renders and compares the reference and 1/64 scores with Table 9 at the precision of the [reviewer-script output](paper/evidence/posthoc/daylight.txt). It requires no download. See the [study guide](experiments/README.md) for details.

## Additional checks

~~~sh
python -m pytest -q tests
python paper/manuscript/check_tables.py
python experiments/replay_development.py
~~~

These commands test the package, check the manuscript tables and replay all 280 exploratory counts for seed 7001, respectively. They require no CIFAR download. The development replay reads the two included original checkpoints and uses temporary storage. [Paper build notes](paper/manuscript/README.md) cover the optional PDF rebuild.

## Guide to the files

- [Study design and reproducibility notes](experiments/README.md) map methods, panels and outputs to the paper.
- [Analysis source](source/teach/validation_analysis.py) computes the paired intervals and transfer comparisons. [Independent count checks](source/teach/validation_audit.py) use a separate calculation.
- [Archived results](results/results.json) contain the unrounded values. The original prediction files and hash receipts sit under [results](results/). [Checkpoints](checkpoints/) contains the original fitted models.
- [Development records](paper/evidence/) preserve exploratory Experiments 8 through 8H and the validation summaries used in the figures.
- [Verification notes](VERIFICATION.md) document the package checks and their limits. [Citation](CITATION.cff) and [rights information](LICENSE) accompany this draft.

Use the top-level commands above for reproduction. The historical modules under source/teach preserve the original study, including research-run safeguards and commands that assume the original repository layout. Do not run those entry points in this standalone copy.

## License

The [MIT License](LICENSE) covers the original Python code only. The authors reserve all rights to the paper, figures, weights, data, results and other original non-code materials. Third-party terms still apply.
