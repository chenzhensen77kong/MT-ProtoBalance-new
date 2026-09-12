from __future__ import annotations

"""Controlled 1-D adaptations of recent medical SSL methods (2025--2026).

Implemented baselines
---------------------
* DyCON (CVPR 2025): EMA teacher, uncertainty-aware consistency (UnCL),
  and focal entropy-aware feature contrast (FeCL).
* Semi-URF (IEEE JBHI 2026): dynamic entropy thresholding, two strong views,
  and uncertainty-guided temporal region filtering/fusion.

The image/volume operations in the original repositories are converted to
alignment-preserving one-dimensional operations.  Both methods use the same
record-disjoint LCU split, WaveFHR-VNet backbone, optimizer, labeled fraction,
validation-only checkpoint selection, and untouched official test split.
"""

import argparse
import copy
import csv
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from loss import DiceLoss
from train_lcu_semi_supervised import (
    DEFAULT_DATA_ROOT,
    atomic_torch_save,
    build_datasets,
    infinite_batches,
    set_seed,
    sigmoid_rampup,
    strong_augment,
    update_ema,
    weak_augment,
)
from ssl_components import WaveFHRVNetSSL, validate


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "trained_model" / "recent_ssl_baselines"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("dycon", "semiurf"), required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--labeled-fraction", type=float, default=0.20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-3)
    parser.add_argument("--num-classes", type=int, default=3)
    parser.add_argument("--unsupervised-weight", type=float, default=0.35)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--rampup-epochs", type=int, default=10)
    parser.add_argument("--ema-decay", type=float, default=0.99)
    parser.add_argument("--dycon-beta-min", type=float, default=0.5)
    parser.add_argument("--dycon-beta-max", type=float, default=5.0)
    parser.add_argument("--dycon-temperature", type=float, default=0.6)
    parser.add_argument("--dycon-gamma", type=float, default=2.0)
    parser.add_argument("--dycon-feature-points", type=int, default=128)
    parser.add_argument("--semiurf-k", type=float, default=0.2)
    parser.add_argument("--semiurf-block-size", type=int, default=96)
    parser.add_argument("--boundary-tolerance", type=int, default=8)
    parser.add_argument("--early-stopping-patience", type=int, default=15)
    parser.add_argument("--min-epochs", type=int, default=15)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=200)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--checkpoint-interval", type=int, default=5)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-val-batches", type=int, default=0)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not 0.0 < args.labeled_fraction < 1.0:
        raise ValueError("--labeled-fraction must be in (0, 1)")
    if args.batch_size < 1 or args.epochs < 1:
        raise ValueError("--batch-size and --epochs must be positive")
    if args.dycon_feature_points < 8:
        raise ValueError("--dycon-feature-points must be at least 8")
    if args.semiurf_block_size < 2:
        raise ValueError("--semiurf-block-size must be at least 2")
    if args.early_stopping_patience < 1 or args.checkpoint_interval < 1:
        raise ValueError("patience and checkpoint interval must be positive")


def supervised_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    dice_loss: nn.Module,
    cross_entropy: nn.Module,
) -> torch.Tensor:
    return 0.5 * dice_loss(logits, labels) + 0.5 * cross_entropy(logits, labels)


def entropy(probabilities: torch.Tensor) -> torch.Tensor:
    probabilities = probabilities.float().clamp_min(1.0e-8)
    return -(probabilities * probabilities.log()).sum(dim=1)


def adaptive_beta(epoch: int, total_epochs: int, minimum: float, maximum: float) -> float:
    """Official DyCON exponential schedule from beta_max to beta_min."""
    return maximum * ((minimum / maximum) ** (epoch / max(1, total_epochs)))


def uncertainty_consistency_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    beta: float,
) -> torch.Tensor:
    """Dimension-agnostic implementation of DyCON's official UnCL formula."""
    student_prob = torch.softmax(student_logits.float(), dim=1)
    teacher_prob = torch.softmax(teacher_logits.float().detach(), dim=1)
    student_entropy = entropy(student_prob).unsqueeze(1)
    teacher_entropy = entropy(teacher_prob).unsqueeze(1)
    denominator = torch.exp(beta * student_entropy) + torch.exp(beta * teacher_entropy)
    weighted_difference = (student_prob - teacher_prob).square() / denominator
    return (
        weighted_difference.sum(dim=1)
        + beta * (student_entropy.squeeze(1) + teacher_entropy.squeeze(1))
    ).mean()


def focal_entropy_contrastive_loss(
    student_features: torch.Tensor,
    teacher_features: torch.Tensor,
    pseudo_labels: torch.Tensor,
    temperature: float,
    gamma: float,
    point_count: int,
) -> torch.Tensor:
    """Multi-class 1-D form of DyCON FeCL using teacher pseudo-labels.

    The official 3-D implementation reads dense masks at bottleneck resolution.
    Here the labels of unlabeled records are never loaded; detached teacher
    pseudo-labels provide the equality mask instead.
    """
    length = student_features.shape[-1]
    sampled_labels = F.interpolate(
        pseudo_labels.unsqueeze(1).float(), size=length, mode="nearest"
    ).squeeze(1).long()
    if length > point_count:
        indices = torch.randperm(length, device=student_features.device)[:point_count]
        indices = indices.sort().values
        student_features = student_features.index_select(-1, indices)
        teacher_features = teacher_features.index_select(-1, indices)
        sampled_labels = sampled_labels.index_select(-1, indices)
    student_embeddings = F.normalize(
        student_features.float().transpose(1, 2), dim=-1
    )
    teacher_embeddings = F.normalize(
        teacher_features.float().transpose(1, 2), dim=-1
    )
    batch, points, _ = student_embeddings.shape
    equality = sampled_labels.unsqueeze(2).eq(sampled_labels.unsqueeze(1))
    identity = torch.eye(points, device=student_embeddings.device, dtype=torch.bool)
    positive = equality & ~identity.unsqueeze(0)
    negative = ~equality

    similarities = torch.matmul(
        student_embeddings, student_embeddings.transpose(1, 2)
    ) / temperature
    similarities = similarities - similarities.amax(dim=-1, keepdim=True).detach()
    exponentials = similarities.exp() * ~identity.unsqueeze(0)
    negative_sum = (exponentials * negative).sum(dim=-1, keepdim=True)
    probability = exponentials / (exponentials + negative_sum + 1.0e-18)
    positive_loss = -torch.log(probability.clamp_min(1.0e-18))
    focal_weight = (1.0 - probability).clamp_min(0.0).pow(gamma)
    positive_count = positive.sum(dim=-1).clamp_min(1)
    student_loss = (
        (positive_loss * focal_weight * positive).sum(dim=-1) / positive_count
    ).mean()

    cross_similarity = torch.matmul(
        student_embeddings, teacher_embeddings.detach().transpose(1, 2)
    ).clamp(-0.999, 0.999)
    hard_negative = negative & (cross_similarity > 0.3)
    if hard_negative.any():
        cross_loss = -torch.log1p(-cross_similarity[hard_negative]).mean()
    else:
        cross_loss = student_loss * 0.0
    return student_loss + cross_loss


def dycon_step(
    student: WaveFHRVNetSSL,
    teacher: WaveFHRVNetSSL,
    labeled_signals: torch.Tensor,
    labels: torch.Tensor,
    unlabeled_signals: torch.Tensor,
    dice_loss: nn.Module,
    cross_entropy: nn.Module,
    unsupervised_scale: float,
    beta: float,
    temperature: float,
    gamma: float,
    feature_points: int,
) -> tuple[torch.Tensor, torch.Tensor, float, int, int]:
    labeled_logits = student(labeled_signals)
    supervised = supervised_loss(labeled_logits, labels, dice_loss, cross_entropy)
    weak_view = weak_augment(unlabeled_signals)
    strong_view = strong_augment(unlabeled_signals)
    with torch.no_grad():
        teacher_logits, teacher_features = teacher(weak_view, return_features=True)
        pseudo_labels = teacher_logits.float().argmax(dim=1)
    student_logits, student_features = student(strong_view, return_features=True)
    uncl = uncertainty_consistency_loss(student_logits, teacher_logits, beta)
    fecl = focal_entropy_contrastive_loss(
        student_features,
        teacher_features,
        pseudo_labels,
        temperature,
        gamma,
        feature_points,
    )
    mean_consistency = F.mse_loss(
        torch.softmax(student_logits.float(), dim=1),
        torch.softmax(teacher_logits.float().detach(), dim=1),
    )
    unsupervised = mean_consistency + 0.5 * (uncl + fecl)
    total = supervised + unsupervised_scale * unsupervised
    correct = int((labeled_logits.argmax(dim=1) == labels).sum().item())
    return total, unsupervised, 1.0, correct, labels.numel()


def masked_cross_entropy(
    logits: torch.Tensor,
    pseudo_labels: torch.Tensor,
    reliable: torch.Tensor,
) -> torch.Tensor:
    point_loss = F.cross_entropy(logits.float(), pseudo_labels, reduction="none")
    return point_loss[reliable].mean() if reliable.any() else logits.sum() * 0.0


def uncertainty_guided_temporal_fusion(
    signals: torch.Tensor,
    pseudo_labels: torch.Tensor,
    reliable: torch.Tensor,
    uncertainty: torch.Tensor,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One-dimensional counterpart of Semi-URF uncertainty-region exchange."""
    donor_signals = signals.roll(1, dims=0)
    donor_labels = pseudo_labels.roll(1, dims=0)
    donor_reliable = reliable.roll(1, dims=0)
    donor_uncertainty = uncertainty.roll(1, dims=0)
    fused_signals = signals.clone()
    fused_labels = pseudo_labels.clone()
    fused_reliable = reliable.clone()
    length = signals.shape[-1]
    for start in range(0, length, block_size):
        stop = min(length, start + block_size)
        current_score = uncertainty[:, start:stop].mean(dim=1)
        donor_score = donor_uncertainty[:, start:stop].mean(dim=1)
        replace = donor_score < current_score
        if replace.any():
            fused_signals[replace, :, start:stop] = donor_signals[replace, :, start:stop]
            fused_labels[replace, start:stop] = donor_labels[replace, start:stop]
            fused_reliable[replace, start:stop] = donor_reliable[replace, start:stop]
    return fused_signals, fused_labels, fused_reliable


def semiurf_step(
    model: WaveFHRVNetSSL,
    labeled_signals: torch.Tensor,
    labels: torch.Tensor,
    unlabeled_signals: torch.Tensor,
    dice_loss: nn.Module,
    cross_entropy: nn.Module,
    unsupervised_scale: float,
    threshold_k: float,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, float, int, int]:
    labeled_logits = model(labeled_signals)
    supervised = supervised_loss(labeled_logits, labels, dice_loss, cross_entropy)
    weak_view = weak_augment(unlabeled_signals)
    with torch.no_grad():
        weak_logits = model(weak_view)
        weak_probabilities = torch.softmax(weak_logits.float(), dim=1)
        pseudo_labels = weak_probabilities.argmax(dim=1)
        uncertainty = entropy(weak_probabilities)
        per_signal_mean = uncertainty.mean(dim=1)
        per_signal_std = uncertainty.std(dim=1)
        dynamic_threshold = (per_signal_mean + threshold_k * per_signal_std).mean()
        reliable = uncertainty <= dynamic_threshold

    strong_first = strong_augment(unlabeled_signals)
    strong_second = strong_augment(unlabeled_signals)
    fused_signal, fused_label, fused_reliable = uncertainty_guided_temporal_fusion(
        strong_first,
        pseudo_labels,
        reliable,
        uncertainty,
        block_size,
    )
    first_logits = model(strong_first)
    second_logits = model(strong_second)
    fused_logits = model(fused_signal)
    unsupervised = (
        masked_cross_entropy(first_logits, pseudo_labels, reliable)
        + masked_cross_entropy(second_logits, pseudo_labels, reliable)
        + masked_cross_entropy(fused_logits, fused_label, fused_reliable)
    ) / 3.0
    total = supervised + unsupervised_scale * unsupervised
    correct = int((labeled_logits.argmax(dim=1) == labels).sum().item())
    return (
        total,
        unsupervised,
        float(reliable.float().mean().item()),
        correct,
        labels.numel(),
    )


def save_best(
    path: Path,
    args: argparse.Namespace,
    epoch: int,
    model: nn.Module,
    metrics: tuple[float, float, float, list[float], float],
) -> None:
    val_loss, val_accuracy, val_dice, class_dice, boundary_f1 = metrics
    atomic_torch_save(
        {
            "epoch": epoch,
            "method": args.method,
            "adaptation": "alignment-preserving 1-D WaveFHR-VNet reproduction",
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "val_mean_dice": val_dice,
            "val_class_dice": class_dice,
            "val_boundary_f1": boundary_f1,
            "model_state_dict": model.state_dict(),
            "arguments": vars(args),
        },
        path,
    )


def main() -> None:
    args = parse_args()
    validate_args(args)
    set_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this experiment")
    device = torch.device("cuda:0")
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir
        else (DEFAULT_OUTPUT_ROOT / args.method).resolve()
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    (
        labeled_dataset,
        unlabeled_dataset,
        val_dataset,
        labeled_records,
        unlabeled_records,
    ) = build_datasets(args.data_root.resolve(), args.labeled_fraction, args.seed)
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
    unlabeled_loader = DataLoader(
        unlabeled_dataset,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed + 1),
        **loader_options,
    )
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_options)

    student = WaveFHRVNetSSL(1, args.num_classes, wavelet="db4").to(device)
    teacher = None
    if args.method == "dycon":
        teacher = copy.deepcopy(student).to(device)
        teacher.requires_grad_(False)
    optimizer = torch.optim.Adam(
        student.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        fused=True,
    )
    dice_loss = DiceLoss().to(device)
    cross_entropy = nn.CrossEntropyLoss().to(device)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler(
        "cuda", enabled=args.amp and amp_dtype == torch.float16
    )
    best_path = output_dir / f"model_{args.method}_best.pt"
    history_path = output_dir / "history.csv"
    with history_path.open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerow(
            [
                "epoch",
                "total_loss",
                "unsupervised_loss",
                "unsupervised_scale",
                "accepted_fraction",
                "labeled_accuracy",
                "val_loss",
                "val_accuracy",
                "val_macro_dice",
                "val_dice_0",
                "val_dice_1",
                "val_dice_2",
                "val_boundary_f1",
                "epoch_seconds",
                "peak_gpu_gib",
            ]
        )

    print(
        f"Method {args.method.upper()} | labeled {len(labeled_dataset)} segments / "
        f"{labeled_records} records | unlabeled {len(unlabeled_dataset)} / "
        f"{unlabeled_records} | validation {len(val_dataset)} | test untouched",
        flush=True,
    )
    best_val_dice = -1.0
    epochs_without_improvement = 0
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats(device)
        student.train()
        if teacher is not None:
            teacher.train()
        labeled_iterator = infinite_batches(labeled_loader)
        total_sum = 0.0
        unsupervised_sum = 0.0
        coverage_sum = 0.0
        correct = 0
        points = 0
        processed = 0
        if epoch <= args.warmup_epochs:
            unsupervised_scale = 0.0
        else:
            unsupervised_scale = args.unsupervised_weight * sigmoid_rampup(
                epoch - args.warmup_epochs, args.rampup_epochs
            )
        beta = adaptive_beta(
            epoch, args.epochs, args.dycon_beta_min, args.dycon_beta_max
        )

        for batch_index, unlabeled_batch in enumerate(unlabeled_loader, start=1):
            labeled_batch = next(labeled_iterator)
            labeled_signals = labeled_batch["fhrs"].to(device, non_blocking=True)
            labels = labeled_batch["labels"].to(device, non_blocking=True)
            unlabeled_signals = unlabeled_batch["fhrs"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=args.amp):
                if args.method == "dycon":
                    assert teacher is not None
                    total, unsupervised, coverage, batch_correct, batch_points = (
                        dycon_step(
                            student,
                            teacher,
                            labeled_signals,
                            labels,
                            unlabeled_signals,
                            dice_loss,
                            cross_entropy,
                            unsupervised_scale,
                            beta,
                            args.dycon_temperature,
                            args.dycon_gamma,
                            args.dycon_feature_points,
                        )
                    )
                else:
                    total, unsupervised, coverage, batch_correct, batch_points = (
                        semiurf_step(
                            student,
                            labeled_signals,
                            labels,
                            unlabeled_signals,
                            dice_loss,
                            cross_entropy,
                            unsupervised_scale,
                            args.semiurf_k,
                            args.semiurf_block_size,
                        )
                    )
            if not torch.isfinite(total):
                raise FloatingPointError(
                    f"Non-finite loss at epoch {epoch}, batch {batch_index}"
                )
            if scaler.is_enabled():
                scaler.scale(total).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                total.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                optimizer.step()
            if teacher is not None:
                update_ema(student, teacher, args.ema_decay)

            total_sum += float(total.item())
            unsupervised_sum += float(unsupervised.item())
            coverage_sum += coverage
            correct += batch_correct
            points += batch_points
            processed += 1
            if batch_index == 1 or batch_index % args.log_interval == 0:
                print(
                    f"Epoch {epoch}/{args.epochs} | batch {batch_index}/{len(unlabeled_loader)} | "
                    f"loss {total_sum / processed:.4f} | unsup "
                    f"{unsupervised_sum / processed:.4f} | scale {unsupervised_scale:.3f} | "
                    f"accepted {100.0 * coverage_sum / processed:.1f}%",
                    flush=True,
                )
            if args.max_train_batches and batch_index >= args.max_train_batches:
                break
        if not processed:
            raise RuntimeError("No training batches were processed")

        validation_model = teacher if teacher is not None else student
        metrics = validate(
            validation_model,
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
        val_loss, val_accuracy, val_dice, class_dice, boundary_f1 = metrics
        improved = val_dice > best_val_dice + 1.0e-6
        if improved:
            best_val_dice = val_dice
            epochs_without_improvement = 0
            if args.save:
                save_best(best_path, args, epoch, validation_model, metrics)
        else:
            epochs_without_improvement += 1

        epoch_seconds = time.perf_counter() - epoch_start
        peak_gpu_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
        with history_path.open("a", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow(
                [
                    epoch,
                    total_sum / processed,
                    unsupervised_sum / processed,
                    unsupervised_scale,
                    coverage_sum / processed,
                    correct / max(1, points),
                    val_loss,
                    val_accuracy,
                    val_dice,
                    *class_dice,
                    boundary_f1,
                    epoch_seconds,
                    peak_gpu_gib,
                ]
            )
        print(
            f"Epoch {epoch} done | val Macro Dice {val_dice:.4f} | "
            f"class {[round(value, 4) for value in class_dice]} | "
            f"BF1 {boundary_f1:.4f} | best {best_val_dice:.4f} | "
            f"patience {epochs_without_improvement}/{args.early_stopping_patience} | "
            f"{epoch_seconds:.1f}s | peak {peak_gpu_gib:.2f} GiB",
            flush=True,
        )
        if (
            args.save
            and epoch % args.checkpoint_interval == 0
            and not improved
        ):
            atomic_torch_save(
                {
                    "epoch": epoch,
                    "method": args.method,
                    "model_state_dict": validation_model.state_dict(),
                    "arguments": vars(args),
                },
                output_dir / f"model_{args.method}_epoch_{epoch}.pt",
            )
        if (
            epoch >= args.min_epochs
            and epochs_without_improvement >= args.early_stopping_patience
        ):
            print(f"Early stopping at epoch {epoch}", flush=True)
            break

    print(f"Best validation Macro Dice: {best_val_dice:.4f}", flush=True)
    print(f"Best checkpoint: {best_path}", flush=True)


if __name__ == "__main__":
    main()
