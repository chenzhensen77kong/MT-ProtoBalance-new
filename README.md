<div align="center">

# MT-ProtoBalance

### Less annotation. More balanced temporal learning.

**Class-Balanced Temporal Prototype Mean Teacher for<br>Label-Efficient Fetal Heart Rate Event Segmentation**

<p>
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.12.1-EE4C2C?style=flat-square">
  <img alt="Task" src="https://img.shields.io/badge/Task-1D%20segmentation-168B8A?style=flat-square">
  <img alt="Research code" src="https://img.shields.io/badge/Status-Research%20code-64748B?style=flat-square">
</p>

[Overview](#overview) · [Architecture](#architecture) · [Results](#results) · [Quick start](#quick-start) · [中文指南](docs/README_zh.md)

</div>

---

## Overview

MT-ProtoBalance learns **Normal / Acceleration / Deceleration** segmentation from partially labeled fetal heart rate recordings. It combines a wavelet encoder-decoder with an EMA teacher, prior-aware pseudo-label balancing, and delayed temporal prototype regularization.

| Label-efficient | Class-aware | Single-network inference |
|:---:|:---:|:---:|
| **20%** labeled training records in the main protocol | **3** point-wise event classes | Teacher/prototype machinery is training-only |

<p align="center">
  <img src="assets/fig1_method_flow.png" width="100%" alt="MT-ProtoBalance training workflow: labeled supervision, EMA teacher, class-balanced pseudo-labels and temporal prototypes">
</p>

### Three complementary ingredients

1. **A stable teacher.** Supervised warm-up and gradual consistency ramp-up reduce dependence on early pseudo-labels.
2. **Balanced pseudo-supervision.** Fixed thresholds derived from labeled class priors and equal-per-class loss contributions address majority-class domination.
3. **Delayed temporal prototypes.** A low-weight class-stratified objective organizes accepted bottleneck features around EMA class prototypes.

The release includes the proposed method, full supervision, Mean Teacher, and eight recent **controlled 1-D adaptations**. Their image-specific operations are adapted to temporally aligned FHR inputs; these are not the original authors' benchmark implementations.

## Architecture

The shared single-basis **WaveFHR-VNet** backbone combines db4 wavelet decomposition, approximation-detail interaction, attention-refined detail skips, a transformer bottleneck, and inverse-wavelet reconstruction. Input: `B × 1 × 4800`. Output logits: `B × 3 × 4800`.

<p align="center">
  <img src="assets/fig2_backbone.png" width="100%" alt="WaveFHR-VNet encoder-decoder and approximation-detail interaction gate">
</p>

The backbone and interaction design build on earlier WaveFHR work. MT-ProtoBalance's focus is the **semi-supervised training strategy**, not a claim that every backbone component is new. See [source attribution](THIRD_PARTY_NOTICES.md).

## Results

### Public LCU benchmark

Reported held-out test results from the manuscript's fixed LCU split. Semi-supervised methods use **20% labeled records**, the shared backbone, and validation-only model selection. Scores below are percentages.

| Method | Labeled records | Macro Dice ↑ |
|:---|:---:|---:|
| Full supervision | 100% | 66.25 |
| Labeled only | 20% | 57.73 |
| Mean Teacher | 20% | 55.94 |
| DyCON-1D | 20% | 61.32 |
| BoCLIS-1D | 20% | 59.29 |
| CGS-1D | 20% | 55.02 |
| UGAC-1D | 20% | 57.75 |
| DuCiSC-1D | 20% | 61.67 |
| Semi-URF-1D | 20% | 59.94 |
| DSAF-1D | 20% | 60.16 |
| DVDF-1D | 20% | 56.64 |
| **MT-ProtoBalance** | **20%** | **67.08** |

MT-ProtoBalance has the highest Macro Dice among the evaluated recent adaptations on this split. This does not imply superiority on every metric: Semi-URF-1D has a higher Boundary F1. Full supervision remains stronger on the four-center average.

### Adding newly collected unlabeled recordings

Each institutional model is retrained using its **own native training split**, supplemented with newly collected unlabeled recordings. Each is evaluated on its own unchanged held-out test set; this is not frozen LCU-to-center transfer.

| Dataset | Native training pool | + Unlabeled supplement | Macro Dice gain |
|:---|---:|---:|---:|
| GMU-DB-84 | 55.54 | **59.52** | +3.98 pp |
| JNU-DB-331 | 66.82 | **71.02** | +4.21 pp |
| SMU-DB-234 | 58.70 | **59.78** | +1.08 pp |

The supplement contains 1,485 eligible signal windows and requires no additional event annotations. Per-epoch optimizer updates are matched; validation stopping can produce different total training lengths. Detailed experimental boundaries are in [Reproducibility](docs/REPRODUCIBILITY.md).

<details>
<summary><strong>Component analysis: where the gains come from</strong></summary>

<p align="center"><img src="assets/fig5_ablation.png" width="560" alt="Four-setting ablation: class balance supplies the main gain and temporal prototypes add a smaller improvement"></p>

Stabilized MT → class balance raises Macro Dice from 58.41 to 66.81; adding prototypes reaches 67.08. Dec Dice changes slightly downward at the final step (68.37 → 68.31). The chart retains the original values and a zero baseline.

</details>

## Quick start

### 1. Environment

```bash
git clone https://github.com/chenzhensen77kong/MT-ProtoBalance.git
cd MT-ProtoBalance
conda env create -f environment.yml
conda activate mt-protobalance
```

Install the PyTorch build used by the experiments on a compatible NVIDIA system:

```bash
python -m pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cu130
```

The recorded environment is Python 3.12, PyTorch 2.12.1 + CUDA 13.0, NumPy 2.5.1 and PyWavelets 1.8.0. For a different accelerator, select a compatible PyTorch build; identical numerical behavior is not guaranteed. The backbone has approximately **207.76 million parameters**: use a CUDA-capable GPU for full experiments. CPU execution is useful for lightweight checks, not a claim of practical full-training speed.

### 2. Prepare data

Place **preprocessed**, record-disjoint data in this structure:

```text
data/LCU_DB-66/
├── train_sigs/       # record001_seg0.npy, ...
├── train_labels/     # matching filenames
├── val_sigs/
├── val_labels/
├── test_sigs/
└── test_labels/
```

Each signal and label array has shape `(4800,)`. Signals are in bpm before loading; the loader divides them by 255. Labels are `0=Normal`, `1=Acceleration`, `2=Deceleration`; legacy `-1` is mapped to `2`. Do not normalize signals twice. All segments belonging to a recording must stay in the same train/validation/test partition.

**No clinical data or checkpoints are bundled.** Public LCU/FHRMA access, institutional data restrictions, record naming, and extra-unlabeled input are described in [Data guide](docs/DATA.md). This repository expects prepared arrays; it does not include a complete raw-data conversion pipeline or the original subject-level split manifests.

### 3. Train MT-ProtoBalance

```bash
python train_lcu_mean_teacher_protobalance.py --data-root data/LCU_DB-66 --output-dir trained_model/LCU_DB-66-mt-protobalance --labeled-fraction 0.20 --seed 200 --epochs 100 --batch-size 8 --no-full-checkpoint
```

The defaults include five warm-up epochs, a ten-epoch ramp, EMA decay 0.99, unlabeled loss weight 0.35, prototype start epoch 8, and prototype loss weight 0.02. `--no-full-checkpoint` skips the large optimizer/resume checkpoint while retaining the best teacher. Omit it if resumable training is required.

<details>
<summary><strong>Train the baselines</strong></summary>

```bash
# Full supervision
python train_lcu.py --data-root data/LCU_DB-66 --epochs 100 --early-stopping-patience 15 --min-epochs 15

# Original Mean Teacher
python train_lcu_semi_supervised.py --data-root data/LCU_DB-66 --labeled-fraction 0.20 --early-stopping-patience 15 --min-epochs 15

# DyCON or Semi-URF
python train_recent_ssl_baselines.py --method dycon --data-root data/LCU_DB-66

# BoCLIS, CGS, UGAC or DuCiSC
python train_additional_ieee_ssl_baselines.py --method boclis --data-root data/LCU_DB-66

# DSAF or DVDF
python train_2026_ieee_ssl_baselines.py --method dsaf --data-root data/LCU_DB-66
```

Use `--help` for each script's options. Model selection must use validation data, not test results. Some adaptations contain multiple networks and need more memory than the main method.

</details>

<details>
<summary><strong>Add an unlabeled supplement</strong></summary>

```bash
python train_lcu_mean_teacher_protobalance.py --data-root data/GMU_DB-84 --output-dir trained_model/GMU-extra --extra-unlabeled-dir data/extra_unlabeled --external-sampling-fraction 0.50 --labeled-fraction 0.20 --seed 200 --no-full-checkpoint
```

Repeat with JNU or SMU using its own training, validation and test split. `extra_unlabeled` contains only prepared 4800-point `.npy` signals, not labels. Raw `.fetal` clinical exports are neither redistributed nor directly accepted by this entry point.

</details>

### 4. Evaluate a checkpoint

```bash
python evaluate.py --data-root data/LCU_DB-66 --checkpoint trained_model/LCU_DB-66-mt-protobalance/model_LCU_mt_protobalance_teacher_best.pt --output results/lcu.json --trusted-checkpoint
```

The example assumes a checkpoint **you generated yourself**. `--trusted-checkpoint` allows Python pickle used by local experiment checkpoints; never enable it for an untrusted file. Omit the flag for safe tensor-only loading. The evaluator runs no fitting or test-time adaptation and reports global-confusion Macro Dice, per-class Dice, and boundary metrics.

### 5. Run lightweight checks

```bash
python -m unittest discover -s tests -v
```

These checks use synthetic tensors only and are not new clinical experiments.

## Repository map

```text
MT-ProtoBalance/
├── train_lcu_mean_teacher_protobalance.py  # proposed training algorithm
├── ssl_components.py                    # shared model, prototype bank, validation
├── WaveFHR_VNet.py                      # wavelet encoder-decoder
├── WaveFHR_VNet_parts.py                # DWT/IDWT, gate, attention and convolution
├── train_lcu.py                         # full supervision
├── train_lcu_semi_supervised.py          # Mean Teacher and split utilities
├── train_*ssl_baselines.py              # eight recent 1-D adaptations
├── evaluate.py                         # one-checkpoint / one-test-set CLI
├── evaluation_metrics.py               # original experimental metrics
├── assets/                             # approved method and result figures
├── docs/                               # data, reproducibility, Chinese guide
└── tests/                              # synthetic integrity checks
```

## Attribution and reuse

This is research software for methodological evaluation, **not a validated clinical diagnostic system**. Refer to [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the inherited backbone and baseline attribution. No journal acceptance or publication status is implied by this repository. Final paper citation metadata will be added when available; no DOI is invented here.

No new blanket software license is assigned by this release. Existing third-party rights remain in force; obtain the authors' permission where a license has not been specified.

---

<div align="center">
<sub>MT-ProtoBalance · Temporal learning with fewer annotations</sub>
</div>
