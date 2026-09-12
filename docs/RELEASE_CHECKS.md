# Release checks

Checks performed locally on the release directory:

- Seven synthetic unit tests passed: record-disjoint selection, prior thresholds, equal-per-class loss and gradients, empty pseudo-label masks, prototype initialization, signal/label loading, and global evaluation metrics.
- All seven training/evaluation command-line entry points passed `--help` import checks.
- The original ten training/model source files preserve their function and class ASTs. Changes are limited to module documentation, shared-module imports, and portable default input paths.
- The shared model/prototype/validation definitions and evaluation metric definitions are AST-identical to their experiment sources.
- Local README image and document links resolve.
- The release excludes clinical arrays, labels, model checkpoints and raw exports. Text checks found no Windows absolute drive paths or common credential/private-key patterns.

These checks do not constitute a new training run, clinical validation, or proof of exact numerical reproducibility on unavailable datasets. See [reproducibility notes](REPRODUCIBILITY.md).
