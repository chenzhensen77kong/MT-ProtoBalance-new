# Data interface and privacy

## Inputs

Use one signal array and one label array per segment, both `(4800,)`, at 4 Hz (20 minutes). The signal loader divides bpm values by 255. Labels are integer class IDs: Normal 0, Acceleration 1, Deceleration 2. The legacy -1 label is converted to 2.

The expected folders are `train_sigs`, `train_labels`, `val_sigs`, `val_labels`, `test_sigs`, and `test_labels`. Paired filenames must match exactly. Split by recording before extracting overlapping segments. Never let segments of one recording cross partitions.

Within the training partition, labeled selection is deterministic for the supplied seed. Names such as `record001_seg0.npy` group by the prefix before `_seg`; `record001_0.npy` groups by stripping the final numeric segment suffix. Use this naming contract to avoid segment-level label leakage. Inspect `record_id()` and `split_labeled_records()` before using another naming scheme.

For simulated semi-supervision, the split collector requires matching label filenames for the native training cohort; it loads annotation arrays only for selected labeled records. External supplementary data have no label-file requirement and must be passed separately.

## Public benchmark

LCU-DB-66 is the public 66-record annotated subset described by Boudet et al., *Fetal heart rate signal dataset for training morphological analysis methods and evaluating them against an expert consensus*, Preprints, 2019, DOI: [10.20944/preprints201907.0039.v1](https://doi.org/10.20944/preprints201907.0039.v1).

Public source: [FHRMA repository](https://github.com/data-coeur/FHRMA). Respect its data terms. The manuscript uses its own record-level partition (39 train / 13 validation / 14 test); this is not a claim that the source provides this split as an official benchmark. The original split manifests and raw-to-array conversion are not included, so newly constructed splits will not reproduce the reported table exactly.

## Institutional data

GMU-DB-84, JNU-DB-331 and SMU-DB-234 were previously collected by the research team. Their cohort provenance is described in Bai et al., *Comparison of fetal heart rate baseline estimation by the cardiotocograph network and clinicians: A multidatabase retrospective assessment study*, 2023, DOI: [10.3389/fcvm.2023.1059211](https://doi.org/10.3389/fcvm.2023.1059211).

These cohorts and the newly collected unlabeled recordings are not redistributed. Access requires institutional authorization and applicable ethics/data-use approval.

## Additional unlabeled signals

`--extra-unlabeled-dir` accepts a directory of one-dimensional 4800-point `.npy` signals in bpm. It must contain training-only recordings, not validation/test signals. No label arrays are read. The experiment used 1,485 eligible windows; the source archive and private file manifest are excluded.

Raw `.fetal` files require preprocessing before this interface. The clinical extraction pipeline is not part of this public code bundle. Do not upload raw exports, individual-level labels, checkpoints, or private path manifests to the repository.
