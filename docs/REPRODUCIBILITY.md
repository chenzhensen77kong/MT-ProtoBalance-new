# Reproducibility notes

## What this release includes

- MT-ProtoBalance, full supervision, and Mean Teacher training entry points.
- Eight controlled temporal adaptations: DyCON, BoCLIS, CGS, UGAC, DuCiSC, Semi-URF, DSAF, and DVDF.
- WaveFHR model components, prototype bank, validation and held-out evaluation metrics.
- Environment specification, synthetic checks, and aggregate manuscript results in the README.

`ssl_components.py` extracts the existing `WaveFHRVNetSSL`, `TemporalPrototypeBank`, and `validate` definitions without altering their bodies. `evaluation_metrics.py` preserves the saved experiment evaluator's `safe_ratio` and `evaluate_one`. Imports and portable default data paths were reorganized for release. `evaluate.py` is a new explicit-path wrapper; it does not fit a model.

## What is not included

Clinical arrays, subject-level split manifests, raw preprocessing, private .fetal extraction, trained checkpoints, experiment path manifests, full local batch orchestration, and the unpublished manuscript submission package are excluded. This is a release of the training/evaluation core, not a claim of one-command reproduction of all study tables.

## Protocol

The main study uses 20% of training recordings as labeled, not 20% of time points. Remaining native signals are unlabeled; test labels are never used for model selection. The defaults are seed 200, Adam, learning rate 1e-4, weight decay 1e-3, batch size 8, at most 100 epochs, and validation early stopping.

MT-ProtoBalance uses fixed labeled-prior thresholds, equal-per-class pseudo-label loss, five warm-up epochs, a ten-epoch ramp, and delayed prototype learning starting at epoch 8. It does not use the dynamic threshold or uncertain-region exchange mechanisms of other compared methods.

All eight recent adaptations are evaluated on LCU in the manuscript. Four-database same-domain experiments retrain each anchor method separately per dataset. Frozen cross-center evaluation is a different experiment. Do not treat these protocols as interchangeable.

The external-unlabeled experiment retains each institutional dataset's labeled split and uses an equal native/external unlabeled sampler. Optimizer updates per epoch are fixed; early stopping makes total updates differ. The three improvements in the README are single-split observations, not proof that every metric improves or that added data always help.

## Numerical details

Held-out Macro Dice is computed from the global confusion matrix, averaging Normal, Acceleration and Deceleration equally. Boundary tolerance is 8 samples (2 seconds at 4 Hz). Validation uses the original smoothed per-class Dice implementation; the held-out evaluator preserves zero-denominator behavior from the existing evaluation code.

The LCU main table and component-study rerun have minor last-digit differences for the full model (e.g., Dec Dice 68.30 vs 68.31; Boundary F1 19.66 vs 19.70). They are retained as separate reported runs, not silently merged. The main-table Macro Dice remains 67.08 in both.

The backbone has about 207.76M parameters. Exact reproducibility depends on the same prepared arrays, record partitions, seed, hardware/software and model-selection configuration; synthetic tests verify interfaces, not clinical performance.
