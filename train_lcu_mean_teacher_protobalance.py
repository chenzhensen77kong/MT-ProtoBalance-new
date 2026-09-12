from __future__ import annotations

"""MeanTeacher-ProtoBalance for semi-supervised FHR point segmentation.

The method combines an EMA teacher with class-balanced temporal prototypes,
using:

* supervised-only warm-up;
* fixed, training-prior-derived per-class confidence thresholds;
* equal-per-class pseudo-label loss rather than global point averaging;
* a small delayed prototype loss;
* macro-Dice model selection and early stopping.

No full-supervision checkpoint is loaded.  Only the selected labeled records'
labels are read during training, so the 20% label protocol remains fair.
"""

import argparse
import copy
import csv
import shutil
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Sampler

from loss import DiceLoss
from train_lcu_semi_supervised import (
    DEFAULT_DATA_ROOT,
    UnlabeledCTGDataset,
    atomic_torch_save,
    build_datasets,
    infinite_batches,
    set_seed,
    sigmoid_rampup,
    strong_augment,
    update_ema,
    weak_augment,
)
from ssl_components import (
    TemporalPrototypeBank,
    WaveFHRVNetSSL,
    validate,
)


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "trained_model" / "LCU_DB-66-mt-protobalance"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Conservative Mean Teacher + class-balanced prototypes."
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--extra-unlabeled-dir",
        type=Path,
        help=(
            "Optional directory containing additional unlabeled 4800-point .npy "
            "signals. Validation and test data are never read from this directory."
        ),
    )
    parser.add_argument(
        "--external-sampling-fraction",
        type=float,
        default=0.50,
        help=(
            "Fraction of each unlabeled epoch drawn from --extra-unlabeled-dir. "
            "A deterministic two-source sampler is used when external data exist."
        ),
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--labeled-fraction", type=float, default=0.20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--num-classes", type=int, default=3)
    parser.add_argument("--ema-decay", type=float, default=0.99)

    parser.add_argument(
        "--warmup-epochs",
        type=int,
        default=5,
        help="Supervised-only epochs before any unlabeled loss is enabled.",
    )
    parser.add_argument("--rampup-epochs", type=int, default=10)
    parser.add_argument(
        "--unsupervised-weight",
        type=float,
        default=0.35,
        help="Reduced from the original 1.0 to limit confirmation bias.",
    )
    parser.add_argument(
        "--base-confidence",
        type=float,
        default=0.95,
        help="Confidence threshold assigned to the most frequent labeled class.",
    )
    parser.add_argument(
        "--class-balanced-pseudo",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use prior-aware thresholds and equal-per-class pseudo-label loss.",
    )
    parser.add_argument(
        "--minority-threshold-relief",
        type=float,
        default=0.10,
        help="Maximum threshold reduction for rare classes, based only on train labels.",
    )
    parser.add_argument(
        "--pseudo-points-per-class",
        type=int,
        default=4096,
        help="Maximum sampled pseudo-labeled points per class and batch.",
    )

    parser.add_argument(
        "--prototype-learning", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--prototype-start-epoch", type=int, default=8)
    parser.add_argument("--prototype-weight", type=float, default=0.02)
    parser.add_argument("--prototype-momentum", type=float, default=0.97)
    parser.add_argument("--prototype-temperature", type=float, default=0.20)
    parser.add_argument("--prototype-samples-per-class", type=int, default=32)

    parser.add_argument("--boundary-tolerance", type=int, default=8)
    parser.add_argument("--early-stopping-patience", type=int, default=15)
    parser.add_argument("--min-epochs", type=int, default=15)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=200)
    parser.add_argument("--log-interval", type=int, default=25)
    parser.add_argument("--checkpoint-interval", type=int, default=5)
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--amp", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--save", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--full-checkpoint",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Save the large optimizer/resume checkpoint. Disable when only the "
            "best EMA teacher is required or disk space is limited."
        ),
    )
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-val-batches", type=int, default=0)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not 0.0 < args.labeled_fraction < 1.0:
        raise ValueError("--labeled-fraction must be strictly between 0 and 1.")
    if not 0.0 <= args.ema_decay < 1.0:
        raise ValueError("--ema-decay must be in [0, 1).")
    if not 0.0 < args.base_confidence <= 1.0:
        raise ValueError("--base-confidence must be in (0, 1].")
    if not 0.0 <= args.minority_threshold_relief < args.base_confidence:
        raise ValueError("Invalid --minority-threshold-relief.")
    if args.warmup_epochs < 0 or args.rampup_epochs < 0:
        raise ValueError("Warm-up and ramp-up epochs cannot be negative.")
    if args.prototype_start_epoch < args.warmup_epochs:
        raise ValueError("--prototype-start-epoch cannot precede supervised warm-up.")
    if args.pseudo_points_per_class < 1:
        raise ValueError("--pseudo-points-per-class must be positive.")
    if args.early_stopping_patience < 1:
        raise ValueError("--early-stopping-patience must be positive.")
    if args.extra_unlabeled_dir is not None and not args.extra_unlabeled_dir.is_dir():
        raise FileNotFoundError(
            f"--extra-unlabeled-dir not found: {args.extra_unlabeled_dir}"
        )
    if not 0.0 < args.external_sampling_fraction < 1.0:
        raise ValueError("--external-sampling-fraction must be in (0, 1).")


class BalancedTwoSourceSampler(Sampler[int]):
    """Draw an exact, deterministic fraction from each unlabeled source per epoch."""

    def __init__(
        self,
        primary_size: int,
        external_size: int,
        num_samples: int,
        external_fraction: float,
        seed: int,
    ) -> None:
        if min(primary_size, external_size, num_samples) < 1:
            raise ValueError("Sampler source sizes and num_samples must be positive.")
        self.primary_size = primary_size
        self.external_size = external_size
        self.num_samples = num_samples
        self.external_fraction = external_fraction
        self.seed = seed
        self.epoch = 0

    @staticmethod
    def _draw(size: int, count: int, generator: torch.Generator) -> torch.Tensor:
        chunks: list[torch.Tensor] = []
        remaining = count
        while remaining:
            permutation = torch.randperm(size, generator=generator)
            take = min(remaining, size)
            chunks.append(permutation[:take])
            remaining -= take
        return torch.cat(chunks) if chunks else torch.empty(0, dtype=torch.long)

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        external_count = round(self.num_samples * self.external_fraction)
        external_count = min(max(external_count, 1), self.num_samples - 1)
        primary_count = self.num_samples - external_count
        primary = self._draw(self.primary_size, primary_count, generator)
        external = self._draw(self.external_size, external_count, generator)
        indices = torch.cat((primary, external + self.primary_size))
        order = torch.randperm(indices.numel(), generator=generator)
        self.epoch += 1
        yield from indices[order].tolist()

    def __len__(self) -> int:
        return self.num_samples


def labeled_class_statistics(dataset, num_classes: int) -> tuple[torch.Tensor, torch.Tensor]:
    counts = torch.zeros(num_classes, dtype=torch.long)
    for sample in dataset:
        counts += torch.bincount(sample["labels"].reshape(-1), minlength=num_classes)
    prior = counts.float() / counts.sum()
    return counts, prior


def thresholds_from_labeled_prior(
    prior: torch.Tensor, base_confidence: float, minority_relief: float
) -> torch.Tensor:
    relative_frequency = prior / prior.max().clamp_min(1.0e-12)
    thresholds = base_confidence - minority_relief * (1.0 - relative_frequency)
    return thresholds.clamp(min=base_confidence - minority_relief, max=base_confidence)


def class_balanced_pseudo_loss(
    student_logits: torch.Tensor,
    teacher_probabilities: torch.Tensor,
    thresholds: torch.Tensor,
    max_points_per_class: int,
) -> tuple[torch.Tensor, float, list[float], list[int]]:
    confidence, pseudo_labels = teacher_probabilities.detach().float().max(dim=1)
    high_confidence = confidence >= thresholds[pseudo_labels]
    point_loss = F.cross_entropy(student_logits.float(), pseudo_labels, reduction="none")

    class_losses: list[torch.Tensor] = []
    class_coverages: list[float] = []
    selected_counts: list[int] = []
    for class_index in range(thresholds.numel()):
        predicted_class = pseudo_labels == class_index
        selected = high_confidence & predicted_class
        predicted_count = predicted_class.sum().item()
        class_coverages.append(
            selected.sum().item() / predicted_count if predicted_count else 0.0
        )
        indices = torch.nonzero(selected.reshape(-1), as_tuple=False).flatten()
        if indices.numel() > max_points_per_class:
            order = torch.randperm(indices.numel(), device=indices.device)[
                :max_points_per_class
            ]
            indices = indices[order]
        selected_counts.append(indices.numel())
        if indices.numel():
            class_losses.append(point_loss.reshape(-1)[indices].mean())

    if class_losses:
        # Every predicted class contributes equally, regardless of point frequency.
        loss = torch.stack(class_losses).mean()
    else:
        loss = student_logits.sum() * 0.0
    return (
        loss,
        high_confidence.float().mean().item(),
        class_coverages,
        selected_counts,
    )


def global_pseudo_loss(
    student_logits: torch.Tensor,
    teacher_probabilities: torch.Tensor,
    threshold: float,
) -> tuple[torch.Tensor, float, list[float], list[int]]:
    """Conventional globally averaged pseudo-label loss for controlled ablations."""
    confidence, pseudo_labels = teacher_probabilities.detach().float().max(dim=1)
    selected = confidence >= threshold
    point_loss = F.cross_entropy(student_logits.float(), pseudo_labels, reduction="none")
    loss = point_loss[selected].mean() if selected.any() else student_logits.sum() * 0.0
    class_coverages: list[float] = []
    selected_counts: list[int] = []
    for class_index in range(teacher_probabilities.shape[1]):
        predicted_class = pseudo_labels == class_index
        selected_class = selected & predicted_class
        predicted_count = predicted_class.sum().item()
        class_coverages.append(
            selected_class.sum().item() / predicted_count if predicted_count else 0.0
        )
        selected_counts.append(selected_class.sum().item())
    return loss, selected.float().mean().item(), class_coverages, selected_counts


def main() -> None:
    args = parse_args()
    validate_args(args)
    set_seed(args.seed)
    data_root = args.data_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this experiment.")
    device = torch.device("cuda:0")
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True

    (
        labeled_dataset,
        unlabeled_dataset,
        val_dataset,
        labeled_record_count,
        unlabeled_record_count,
    ) = build_datasets(data_root, args.labeled_fraction, args.seed)
    lcu_unlabeled_segment_count = len(unlabeled_dataset)
    extra_unlabeled_segment_count = 0
    if args.extra_unlabeled_dir is not None:
        extra_unlabeled_dir = args.extra_unlabeled_dir.resolve()
        extra_signal_paths = sorted(extra_unlabeled_dir.glob("*.npy"))
        if not extra_signal_paths:
            raise FileNotFoundError(
                f"No .npy signals found in --extra-unlabeled-dir: "
                f"{extra_unlabeled_dir}"
            )
        extra_dataset = UnlabeledCTGDataset(extra_signal_paths)
        extra_unlabeled_segment_count = len(extra_dataset)
        unlabeled_dataset = ConcatDataset([unlabeled_dataset, extra_dataset])
    class_counts, labeled_prior = labeled_class_statistics(
        labeled_dataset, args.num_classes
    )
    if args.class_balanced_pseudo:
        class_thresholds = thresholds_from_labeled_prior(
            labeled_prior, args.base_confidence, args.minority_threshold_relief
        ).to(device)
    else:
        class_thresholds = torch.full(
            (args.num_classes,), args.base_confidence, device=device
        )

    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": True,
        "persistent_workers": args.num_workers > 0,
    }
    labeled_loader = DataLoader(
        labeled_dataset,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
        **loader_options,
    )
    unlabeled_sampler = None
    if extra_unlabeled_segment_count:
        epoch_unlabeled_samples = (
            args.max_train_batches * args.batch_size
            if args.max_train_batches
            else len(unlabeled_dataset)
        )
        unlabeled_sampler = BalancedTwoSourceSampler(
            primary_size=lcu_unlabeled_segment_count,
            external_size=extra_unlabeled_segment_count,
            num_samples=epoch_unlabeled_samples,
            external_fraction=args.external_sampling_fraction,
            seed=args.seed + 1,
        )
    unlabeled_loader = DataLoader(
        unlabeled_dataset,
        shuffle=unlabeled_sampler is None,
        sampler=unlabeled_sampler,
        generator=torch.Generator().manual_seed(args.seed + 1),
        **loader_options,
    )
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_options)

    student = WaveFHRVNetSSL(1, args.num_classes, wavelet="db4").to(device)
    teacher = copy.deepcopy(student).to(device).eval()
    teacher.requires_grad_(False)
    prototypes = TemporalPrototypeBank(
        args.num_classes,
        student.channels * 16,
        args.prototype_momentum,
        args.prototype_temperature,
    ).to(device)
    dice_loss = DiceLoss().to(device)
    cross_entropy = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.Adam(
        student.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        fused=True,
    )
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler(
        "cuda", enabled=args.amp and amp_dtype == torch.float16
    )

    start_epoch = 0
    best_val_dice = -1.0
    epochs_without_improvement = 0
    best_model_path = output_dir / "model_LCU_mt_protobalance_teacher_best.pt"
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        student.load_state_dict(checkpoint["student_state_dict"])
        teacher.load_state_dict(checkpoint["teacher_state_dict"])
        prototypes.load_state_dict(checkpoint["prototype_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if scaler.is_enabled() and checkpoint.get("scaler_state_dict"):
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        start_epoch = int(checkpoint["epoch"])
        best_val_dice = float(checkpoint["best_val_dice"])
        epochs_without_improvement = int(
            checkpoint.get("epochs_without_improvement", 0)
        )
        del checkpoint
        torch.cuda.empty_cache()
        # A crash can occur after a newer best model was saved but before the next
        # periodic full checkpoint. Preserve that newer validation score on resume.
        if best_model_path.is_file():
            saved_best = torch.load(
                best_model_path, map_location="cpu", weights_only=False
            )
            saved_best_dice = float(saved_best.get("val_mean_dice", -1.0))
            if saved_best_dice > best_val_dice:
                best_val_dice = saved_best_dice
                epochs_without_improvement = 0
            del saved_best
        print(f"Resumed from {args.resume} at epoch {start_epoch}", flush=True)

    history_path = output_dir / "history.csv"
    if start_epoch > 0 and history_path.is_file():
        # Remove rows newer than the full checkpoint to prevent duplicate epochs.
        # Keep an automatic backup so interrupted-run metrics remain recoverable.
        backup_path = output_dir / f"history_before_resume_epoch_{start_epoch}.csv"
        if not backup_path.exists():
            shutil.copy2(history_path, backup_path)
        with history_path.open("r", newline="", encoding="utf-8") as history_file:
            history_rows = list(csv.reader(history_file))
        retained_rows = [history_rows[0]] + [
            row for row in history_rows[1:] if row and int(row[0]) <= start_epoch
        ]
        with history_path.open("w", newline="", encoding="utf-8") as history_file:
            csv.writer(history_file).writerows(retained_rows)
        print(
            f"Trimmed history to checkpoint epoch {start_epoch}; backup: {backup_path}",
            flush=True,
        )
    if start_epoch == 0:
        with history_path.open("w", newline="", encoding="utf-8") as history_file:
            csv.writer(history_file).writerow(
                [
                    "epoch",
                    "supervised_loss",
                    "pseudo_loss",
                    "prototype_loss",
                    "unsupervised_scale",
                    "pseudo_coverage",
                    *[f"pseudo_coverage_class_{i}" for i in range(args.num_classes)],
                    "labeled_train_accuracy",
                    "val_loss",
                    "val_accuracy",
                    "val_mean_dice",
                    *[f"val_dice_class_{i}" for i in range(args.num_classes)],
                    "val_boundary_f1",
                    "epoch_seconds",
                    "peak_gpu_gib",
                ]
            )

    print(f"Data root: {data_root}", flush=True)
    print(
        f"Labeled {len(labeled_dataset)} segments / {labeled_record_count} records | "
        f"LCU unlabeled {lcu_unlabeled_segment_count} / "
        f"{unlabeled_record_count} records | external unlabeled "
        f"{extra_unlabeled_segment_count} | total unlabeled "
        f"{len(unlabeled_dataset)} | "
        f"validation {len(val_dataset)} | test untouched",
        flush=True,
    )
    print(
        f"Labeled class counts {class_counts.tolist()} | prior "
        f"{[round(x, 4) for x in labeled_prior.tolist()]} | thresholds "
        f"{[round(x, 4) for x in class_thresholds.tolist()]}",
        flush=True,
    )
    print(
        f"MeanTeacher-ProtoBalance | warm-up {args.warmup_epochs} | "
        f"unsupervised weight {args.unsupervised_weight} | prototype "
        f"{args.prototype_learning} from epoch {args.prototype_start_epoch} "
        f"with weight {args.prototype_weight} | early stop patience "
        f"{args.early_stopping_patience}",
        flush=True,
    )
    if extra_unlabeled_segment_count:
        print(
            f"Compute-matched unlabeled sampling: {len(unlabeled_sampler)} samples "
            f"per epoch, {100.0 * args.external_sampling_fraction:.1f}% external "
            f"({len(unlabeled_loader)} batches)",
            flush=True,
        )

    for epoch_index in range(start_epoch, args.epochs):
        epoch_number = epoch_index + 1
        epoch_start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats(device)
        student.train()
        teacher.eval()
        labeled_iterator = infinite_batches(labeled_loader)
        supervised_sum = 0.0
        pseudo_sum = 0.0
        prototype_sum = 0.0
        coverage_sum = 0.0
        class_coverage_sum = [0.0] * args.num_classes
        correct = 0
        point_count = 0
        processed_batches = 0

        if epoch_number <= args.warmup_epochs:
            unsupervised_scale = 0.0
        else:
            ramp_epoch = epoch_number - args.warmup_epochs
            unsupervised_scale = args.unsupervised_weight * sigmoid_rampup(
                ramp_epoch, args.rampup_epochs
            )
        prototype_active = (
            args.prototype_learning and epoch_number >= args.prototype_start_epoch
        )

        for batch_index, unlabeled_batch in enumerate(unlabeled_loader, start=1):
            labeled_batch = next(labeled_iterator)
            labeled_signals = labeled_batch["fhrs"].to(device, non_blocking=True)
            labels = labeled_batch["labels"].to(device, non_blocking=True)
            unlabeled_signals = unlabeled_batch["fhrs"].to(device, non_blocking=True)
            weak_signals = weak_augment(unlabeled_signals)
            strong_signals = strong_augment(unlabeled_signals)
            optimizer.zero_grad(set_to_none=True)

            with torch.no_grad(), torch.autocast(
                device.type, dtype=amp_dtype, enabled=args.amp
            ):
                teacher_logits, teacher_features = teacher(
                    weak_signals, return_features=True
                )
                teacher_probabilities = torch.softmax(teacher_logits.float(), dim=1)

            with torch.autocast(device.type, dtype=amp_dtype, enabled=args.amp):
                labeled_logits, labeled_features = student(
                    labeled_signals, return_features=True
                )
                strong_logits, strong_features = student(
                    strong_signals, return_features=True
                )
                supervised_loss = 0.5 * dice_loss(
                    labeled_logits, labels
                ) + 0.5 * cross_entropy(labeled_logits, labels)
                if args.class_balanced_pseudo:
                    pseudo_loss, coverage, class_coverage, selected_counts = (
                        class_balanced_pseudo_loss(
                            strong_logits,
                            teacher_probabilities,
                            class_thresholds,
                            args.pseudo_points_per_class,
                        )
                    )
                else:
                    pseudo_loss, coverage, class_coverage, selected_counts = (
                        global_pseudo_loss(
                            strong_logits,
                            teacher_probabilities,
                            args.base_confidence,
                        )
                    )

                # Labeled prototypes are always refreshed; unlabeled features only
                # affect the bank and loss after the delayed activation epoch.
                prototypes.update_from_labels(labeled_features, labels)
                if prototype_active:
                    prototypes.update_from_unlabeled(
                        teacher_features,
                        teacher_probabilities,
                        class_thresholds,
                    )
                    prototype_loss = prototypes.contrastive_loss(
                        strong_features,
                        teacher_probabilities,
                        class_thresholds,
                        args.prototype_samples_per_class,
                    )
                else:
                    prototype_loss = strong_features.sum() * 0.0

                unsupervised_loss = pseudo_loss
                if prototype_active:
                    unsupervised_loss = (
                        unsupervised_loss + args.prototype_weight * prototype_loss
                    )
                total_loss = supervised_loss + unsupervised_scale * unsupervised_loss

            if not torch.isfinite(total_loss):
                raise FloatingPointError(
                    f"Non-finite loss at epoch {epoch_number}, batch {batch_index}."
                )
            if scaler.is_enabled():
                scaler.scale(total_loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                total_loss.backward()
                optimizer.step()
            update_ema(student, teacher, args.ema_decay)

            supervised_sum += supervised_loss.item()
            pseudo_sum += pseudo_loss.item()
            prototype_sum += prototype_loss.item()
            coverage_sum += coverage
            for class_index, value in enumerate(class_coverage):
                class_coverage_sum[class_index] += value
            correct += (labeled_logits.argmax(dim=1) == labels).sum().item()
            point_count += labels.numel()
            processed_batches += 1

            if batch_index == 1 or batch_index % args.log_interval == 0:
                print(
                    f"Epoch {epoch_number}/{args.epochs} | "
                    f"batch {batch_index}/{len(unlabeled_loader)} | "
                    f"sup {supervised_sum / processed_batches:.4f} | "
                    f"pseudo {pseudo_sum / processed_batches:.4f} | "
                    f"proto {prototype_sum / processed_batches:.4f} | "
                    f"u-scale {unsupervised_scale:.3f} | coverage "
                    f"{100.0 * coverage_sum / processed_batches:.1f}% | "
                    f"selected {selected_counts}",
                    flush=True,
                )
            if args.max_train_batches and batch_index >= args.max_train_batches:
                break

        if not processed_batches:
            raise RuntimeError("No training batches were processed.")

        val_loss, val_accuracy, val_mean_dice, val_class_dice, val_boundary_f1 = (
            validate(
                teacher,
                val_loader,
                dice_loss,
                cross_entropy,
                device,
                args.amp,
                amp_dtype,
                args.num_classes,
                args.boundary_tolerance,
                args.max_val_batches,
            )
        )
        epoch_seconds = time.perf_counter() - epoch_start
        peak_gpu_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
        mean_supervised = supervised_sum / processed_batches
        mean_pseudo = pseudo_sum / processed_batches
        mean_prototype = prototype_sum / processed_batches
        mean_coverage = coverage_sum / processed_batches
        mean_class_coverage = [
            value / processed_batches for value in class_coverage_sum
        ]
        labeled_accuracy = correct / point_count

        print(
            f"Epoch {epoch_number} complete | sup {mean_supervised:.4f} | "
            f"pseudo {mean_pseudo:.4f} | proto {mean_prototype:.4f} | "
            f"coverage {100.0 * mean_coverage:.1f}% | labeled acc "
            f"{100.0 * labeled_accuracy:.2f}% | val loss {val_loss:.4f}, "
            f"acc {100.0 * val_accuracy:.2f}%, macro Dice "
            f"{100.0 * val_mean_dice:.2f}%, boundary F1 "
            f"{100.0 * val_boundary_f1:.2f}% | {epoch_seconds:.1f}s | "
            f"peak {peak_gpu_gib:.2f} GiB",
            flush=True,
        )

        with history_path.open("a", newline="", encoding="utf-8") as history_file:
            csv.writer(history_file).writerow(
                [
                    epoch_number,
                    mean_supervised,
                    mean_pseudo,
                    mean_prototype,
                    unsupervised_scale,
                    mean_coverage,
                    *mean_class_coverage,
                    labeled_accuracy,
                    val_loss,
                    val_accuracy,
                    val_mean_dice,
                    *val_class_dice,
                    val_boundary_f1,
                    epoch_seconds,
                    peak_gpu_gib,
                ]
            )

        is_new_best = val_mean_dice > best_val_dice
        if is_new_best:
            best_val_dice = val_mean_dice
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if args.save and is_new_best:
            atomic_torch_save(
                {
                    "epoch": epoch_number,
                    "val_loss": val_loss,
                    "val_accuracy": val_accuracy,
                    "val_mean_dice": val_mean_dice,
                    "val_class_dice": val_class_dice,
                    "val_boundary_f1": val_boundary_f1,
                    "model_state_dict": teacher.state_dict(),
                    "prototype_state_dict": prototypes.state_dict(),
                    "class_thresholds": class_thresholds.detach().cpu(),
                    "labeled_class_prior": labeled_prior,
                    "arguments": vars(args),
                },
                best_model_path,
            )
            print(
                f"Saved new best EMA teacher (macro Dice {val_mean_dice:.4f})",
                flush=True,
            )

        should_checkpoint = (
            epoch_number % args.checkpoint_interval == 0
            or epoch_number == args.epochs
        )
        if args.save and args.full_checkpoint and should_checkpoint:
            atomic_torch_save(
                {
                    "epoch": epoch_number,
                    "best_val_dice": best_val_dice,
                    "epochs_without_improvement": epochs_without_improvement,
                    "student_state_dict": student.state_dict(),
                    "teacher_state_dict": teacher.state_dict(),
                    "prototype_state_dict": prototypes.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scaler_state_dict": (
                        scaler.state_dict() if scaler.is_enabled() else None
                    ),
                    "class_thresholds": class_thresholds.detach().cpu(),
                    "arguments": vars(args),
                },
                output_dir / "last_checkpoint.pt",
            )

        if (
            epoch_number >= args.min_epochs
            and epochs_without_improvement >= args.early_stopping_patience
        ):
            print(
                f"Early stopping at epoch {epoch_number}: no macro-Dice "
                f"improvement for {epochs_without_improvement} epochs.",
                flush=True,
            )
            break

    print(
        f"Training finished. Best validation macro Dice: {best_val_dice:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
