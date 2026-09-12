from __future__ import annotations

"""Controlled 1-D adaptations of two 2026 IEEE JBHI SSL methods.

The fixed protocol is identical to the other recent-method comparisons:
WaveFHR-VNet backbone, LCU record split, 20% labeled records, Adam optimizer,
five supervised warm-up epochs, validation-only checkpoint selection, and an
untouched official test set.

* DSAF-1D: dual students, a shared temporal discriminator, robust dual-source
  EMA targets, uncertainty filtering, and confident-region contrast.
* DVDF-1D: dual-view differential feedback, bottleneck feature reinjection,
  multi-scale semantic refinement, and global semantic aggregation.

The implementations preserve the cited mechanisms while replacing spatial
3-D operations with alignment-preserving temporal equivalents. They are
controlled adaptations, not direct reproductions of the original benchmarks.
"""

import argparse
import copy
import csv
import math
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from loss import DiceLoss
from train_additional_ieee_ssl_baselines import parameters_of, save_best
from train_lcu_semi_supervised import (
    DEFAULT_DATA_ROOT,
    build_datasets,
    infinite_batches,
    set_seed,
    sigmoid_rampup,
    strong_augment,
    update_ema,
    weak_augment,
)
from ssl_components import WaveFHRVNetSSL, validate
from train_recent_ssl_baselines import entropy, masked_cross_entropy, supervised_loss


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "trained_model" / "recent_ssl_baselines"
METHODS = ("dsaf", "dvdf")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--resume",
        type=Path,
        help="Resume from a saved best checkpoint; optimizer and training-only heads are reinitialized.",
    )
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
    parser.add_argument("--confidence", type=float, default=0.85)
    parser.add_argument("--boundary-tolerance", type=int, default=8)
    parser.add_argument("--early-stopping-patience", type=int, default=15)
    parser.add_argument("--min-epochs", type=int, default=15)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=200)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-val-batches", type=int, default=0)

    parser.add_argument("--dsaf-adversarial-weight", type=float, default=0.03)
    parser.add_argument("--dsaf-contrast-weight", type=float, default=0.10)
    parser.add_argument("--dsaf-diversity-weight", type=float, default=0.02)
    parser.add_argument("--dsaf-discriminator-lr", type=float, default=1.0e-4)

    parser.add_argument("--dvdf-refinement-weight", type=float, default=0.50)
    parser.add_argument("--dvdf-feature-weight", type=float, default=0.20)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not 0.0 < args.labeled_fraction < 1.0:
        raise ValueError("--labeled-fraction must be in (0, 1)")
    if args.batch_size < 1 or args.epochs < 1:
        raise ValueError("--batch-size and --epochs must be positive")
    if not 0.0 < args.confidence < 1.0:
        raise ValueError("--confidence must be in (0, 1)")
    if args.early_stopping_patience < 1 or args.min_epochs < 1:
        raise ValueError("early-stopping arguments must be positive")


class TemporalMaskDiscriminator(nn.Module):
    """Shared 1-D discriminator for real labels and predicted masks."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(num_classes, 32, kernel_size=7, stride=4, padding=3),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(32, 64, kernel_size=5, stride=4, padding=2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(64, 1, kernel_size=3, padding=1),
        )

    def forward(self, probabilities: torch.Tensor) -> torch.Tensor:
        return self.network(probabilities.float()).mean(dim=2).squeeze(1)


class DifferentialFeedbackAdapter(nn.Module):
    """Training-only temporal form of DVDF feedback, SAA, and refinement."""

    def __init__(self, feature_channels: int = 1024, num_classes: int = 3) -> None:
        super().__init__()
        hidden = max(64, feature_channels // 8)
        self.difference_gate = nn.Sequential(
            nn.Conv1d(1, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(hidden, feature_channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.global_attention = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(feature_channels, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(hidden, feature_channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.refinement = nn.Sequential(
            nn.Conv1d(feature_channels, feature_channels // 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(feature_channels // 2, num_classes, kernel_size=1),
        )

    def forward(
        self, features: torch.Tensor, difference: torch.Tensor, output_length: int
    ) -> torch.Tensor:
        difference_small = F.interpolate(
            difference.unsqueeze(1).float(),
            size=features.shape[-1],
            mode="linear",
            align_corners=False,
        )
        local_gate = self.difference_gate(difference_small)
        global_gate = self.global_attention(features.float())
        refined = features.float() * (1.0 + 0.25 * local_gate * global_gate)
        logits = self.refinement(refined)
        return F.interpolate(logits, size=output_length, mode="linear", align_corners=False)


@torch.no_grad()
def initialize_dual_teacher(
    first: nn.Module, second: nn.Module, teacher: nn.Module
) -> None:
    for teacher_parameter, first_parameter, second_parameter in zip(
        teacher.parameters(), first.parameters(), second.parameters()
    ):
        teacher_parameter.copy_(0.5 * (first_parameter + second_parameter))
    for teacher_buffer, first_buffer in zip(teacher.buffers(), first.buffers()):
        teacher_buffer.copy_(first_buffer)


@torch.no_grad()
def update_dual_ema(
    first: nn.Module, second: nn.Module, teacher: nn.Module, decay: float
) -> None:
    for teacher_parameter, first_parameter, second_parameter in zip(
        teacher.parameters(), first.parameters(), second.parameters()
    ):
        target = 0.5 * (first_parameter + second_parameter)
        teacher_parameter.mul_(decay).add_(target, alpha=1.0 - decay)
    for teacher_buffer, first_buffer in zip(teacher.buffers(), first.buffers()):
        teacher_buffer.copy_(first_buffer)


def confident_prototype_loss(
    first_features: torch.Tensor,
    second_features: torch.Tensor,
    pseudo_labels: torch.Tensor,
    reliable: torch.Tensor,
    num_classes: int,
) -> torch.Tensor:
    length = first_features.shape[-1]
    labels_small = F.interpolate(
        pseudo_labels.unsqueeze(1).float(), size=length, mode="nearest"
    ).squeeze(1).long()
    reliable_small = F.interpolate(
        reliable.unsqueeze(1).float(), size=length, mode="nearest"
    ).squeeze(1).bool()
    first_normalized = F.normalize(first_features.float(), dim=1)
    second_normalized = F.normalize(second_features.float(), dim=1)
    first_prototypes: list[torch.Tensor] = []
    second_prototypes: list[torch.Tensor] = []
    losses: list[torch.Tensor] = []
    for class_index in range(num_classes):
        mask = reliable_small & (labels_small == class_index)
        if mask.sum() < 2:
            continue
        first_prototype = F.normalize(
            first_normalized.permute(0, 2, 1)[mask].mean(dim=0), dim=0
        )
        second_prototype = F.normalize(
            second_normalized.permute(0, 2, 1)[mask].mean(dim=0), dim=0
        )
        losses.append(1.0 - F.cosine_similarity(first_prototype, second_prototype, dim=0))
        first_prototypes.append(first_prototype)
        second_prototypes.append(second_prototype)
    for index in range(len(first_prototypes)):
        for other in range(index + 1, len(first_prototypes)):
            losses.append(
                F.relu(F.cosine_similarity(first_prototypes[index], first_prototypes[other], dim=0) - 0.2)
            )
            losses.append(
                F.relu(F.cosine_similarity(second_prototypes[index], second_prototypes[other], dim=0) - 0.2)
            )
    return torch.stack(losses).mean() if losses else first_features.sum() * 0.0


def multiscale_semantic_alignment(
    student_features: tuple[torch.Tensor, ...],
    teacher_features: tuple[torch.Tensor, ...],
) -> torch.Tensor:
    losses: list[torch.Tensor] = []
    for student_feature, teacher_feature in zip(student_features, teacher_features):
        student_summary = F.adaptive_avg_pool1d(student_feature.float(), 32).flatten(1)
        teacher_summary = F.adaptive_avg_pool1d(teacher_feature.detach().float(), 32).flatten(1)
        losses.append(
            (1.0 - F.cosine_similarity(student_summary, teacher_summary, dim=1)).mean()
        )
    return torch.stack(losses).mean()


def forward_multiscale(
    model: WaveFHRVNetSSL, signals: torch.Tensor
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    bottleneck, details = model.encode_features(signals)
    logits = model.decode_features(bottleneck, details)
    return logits, (details[0], details[1], details[2], details[3], bottleneck)


def discriminator_update(
    discriminator: TemporalMaskDiscriminator,
    optimizer: torch.optim.Optimizer,
    first: WaveFHRVNetSSL,
    second: WaveFHRVNetSSL,
    labeled_signals: torch.Tensor,
    labels: torch.Tensor,
    unlabeled_signals: torch.Tensor,
    num_classes: int,
    amp: bool,
    amp_dtype: torch.dtype,
) -> float:
    discriminator.requires_grad_(True).train()
    optimizer.zero_grad(set_to_none=True)
    with torch.no_grad(), torch.autocast("cuda", dtype=amp_dtype, enabled=amp):
        fake_first = torch.softmax(first(weak_augment(unlabeled_signals)).float(), dim=1)
        fake_second = torch.softmax(second(strong_augment(unlabeled_signals)).float(), dim=1)
    real = F.one_hot(labels, num_classes).permute(0, 2, 1).float()
    with torch.autocast("cuda", dtype=amp_dtype, enabled=amp):
        real_logits = discriminator(real)
        fake_logits_first = discriminator(fake_first.detach())
        fake_logits_second = discriminator(fake_second.detach())
        loss = F.binary_cross_entropy_with_logits(real_logits, torch.ones_like(real_logits))
        loss = loss + 0.5 * (
            F.binary_cross_entropy_with_logits(fake_logits_first, torch.zeros_like(fake_logits_first))
            + F.binary_cross_entropy_with_logits(fake_logits_second, torch.zeros_like(fake_logits_second))
        )
    loss.backward()
    torch.nn.utils.clip_grad_norm_(discriminator.parameters(), 1.0)
    optimizer.step()
    return float(loss.item())


def dsaf_step(
    first: WaveFHRVNetSSL,
    second: WaveFHRVNetSSL,
    teacher: WaveFHRVNetSSL,
    discriminator: TemporalMaskDiscriminator,
    labeled_signals: torch.Tensor,
    labels: torch.Tensor,
    unlabeled_signals: torch.Tensor,
    dice_loss: nn.Module,
    cross_entropy: nn.Module,
    unsupervised_scale: float,
    confidence_threshold: float,
    adversarial_weight: float,
    contrast_weight: float,
    diversity_weight: float,
    num_classes: int,
) -> tuple[torch.Tensor, torch.Tensor, float, int, int]:
    first_labeled, _ = first(labeled_signals, return_features=True)
    second_labeled, _ = second(weak_augment(labeled_signals), return_features=True)
    supervised = 0.5 * (
        supervised_loss(first_labeled, labels, dice_loss, cross_entropy)
        + supervised_loss(second_labeled, labels, dice_loss, cross_entropy)
    )

    weak_first = weak_augment(unlabeled_signals)
    weak_second = weak_augment(unlabeled_signals)
    strong_first = strong_augment(unlabeled_signals)
    strong_second = strong_augment(unlabeled_signals)
    with torch.no_grad():
        teacher_first = torch.softmax(teacher(weak_first).float(), dim=1)
        # Prediction-level residual source: the EMA teacher supplies temporal
        # stability while the peer student preserves complementary errors.
        teacher_second = torch.softmax(second(weak_second).float(), dim=1)
        teacher_probability = 0.5 * (teacher_first + teacher_second)
        confidence, pseudo_labels = teacher_probability.max(dim=1)
        normalized_entropy = entropy(teacher_probability) / math.log(num_classes)
        view_disagreement = (teacher_first - teacher_second).abs().mean(dim=1)
        uncertainty = 0.7 * normalized_entropy + 0.3 * view_disagreement
        uncertainty_threshold = uncertainty.mean() + 0.25 * uncertainty.std()
        reliable = (confidence >= confidence_threshold) & (uncertainty <= uncertainty_threshold)

    first_unlabeled, first_features = first(strong_first, return_features=True)
    second_unlabeled, second_features = second(strong_second, return_features=True)
    first_probability = torch.softmax(first_unlabeled.float(), dim=1)
    second_probability = torch.softmax(second_unlabeled.float(), dim=1)
    pseudo_consistency = 0.5 * (
        masked_cross_entropy(first_unlabeled, pseudo_labels, reliable)
        + masked_cross_entropy(second_unlabeled, pseudo_labels, reliable)
    )
    pairwise_consistency = (
        ((first_probability - second_probability.detach()) ** 2).mean(dim=1)[reliable].mean()
        if reliable.any()
        else first_unlabeled.sum() * 0.0
    )
    contrastive = confident_prototype_loss(
        first_features, second_features, pseudo_labels, reliable, num_classes
    )
    discriminator.requires_grad_(False).eval()
    adversarial = 0.5 * (
        F.binary_cross_entropy_with_logits(
            discriminator(first_probability), torch.ones(first_probability.shape[0], device=first_probability.device)
        )
        + F.binary_cross_entropy_with_logits(
            discriminator(second_probability), torch.ones(second_probability.shape[0], device=second_probability.device)
        )
    )
    uncertain = ~reliable
    diversity = (
        -((first_probability - second_probability) ** 2).mean(dim=1)[uncertain].mean()
        if uncertain.any()
        else first_unlabeled.sum() * 0.0
    )
    unsupervised = (
        pseudo_consistency
        + 0.25 * pairwise_consistency
        + contrast_weight * contrastive
        + adversarial_weight * adversarial
        + diversity_weight * diversity
    )
    total = supervised + unsupervised_scale * unsupervised
    correct = int((first_labeled.argmax(dim=1) == labels).sum().item())
    return total, unsupervised, float(reliable.float().mean().item()), correct, labels.numel()


def dvdf_step(
    student: WaveFHRVNetSSL,
    teacher: WaveFHRVNetSSL,
    adapter: DifferentialFeedbackAdapter,
    labeled_signals: torch.Tensor,
    labels: torch.Tensor,
    unlabeled_signals: torch.Tensor,
    dice_loss: nn.Module,
    cross_entropy: nn.Module,
    unsupervised_scale: float,
    confidence_threshold: float,
    refinement_weight: float,
    feature_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, float, int, int]:
    labeled_logits, labeled_features = forward_multiscale(student, labeled_signals)
    zero_difference = torch.zeros_like(labels, dtype=torch.float32)
    labeled_refined = adapter(labeled_features[-1], zero_difference, labels.shape[-1])
    supervised = supervised_loss(labeled_logits, labels, dice_loss, cross_entropy)
    supervised = supervised + 0.2 * supervised_loss(
        labeled_refined, labels, dice_loss, cross_entropy
    )

    weak_view = weak_augment(unlabeled_signals)
    strong_view = strong_augment(unlabeled_signals)
    with torch.no_grad():
        teacher_logits, teacher_features = forward_multiscale(teacher, weak_view)
        teacher_probability = torch.softmax(teacher_logits.float(), dim=1)
        confidence, pseudo_labels = teacher_probability.max(dim=1)
        reliable = confidence >= confidence_threshold

    student_weak, _ = forward_multiscale(student, weak_view)
    student_strong, student_features = forward_multiscale(student, strong_view)
    student_weak_probability = torch.softmax(student_weak.float(), dim=1)
    difference = (student_weak_probability - teacher_probability).abs().mean(dim=1)
    refined_logits = adapter(
        student_features[-1], difference.detach(), unlabeled_signals.shape[-1]
    )
    output_consistency = masked_cross_entropy(student_strong, pseudo_labels, reliable)
    refinement = masked_cross_entropy(refined_logits, pseudo_labels, reliable)
    soft_feedback = F.mse_loss(
        torch.softmax(refined_logits.float(), dim=1), teacher_probability
    )
    semantic_alignment = multiscale_semantic_alignment(
        student_features, teacher_features
    )
    unsupervised = (
        output_consistency
        + refinement_weight * (refinement + 0.25 * soft_feedback)
        + feature_weight * semantic_alignment
    )
    total = supervised + unsupervised_scale * unsupervised
    correct = int((labeled_logits.argmax(dim=1) == labels).sum().item())
    return total, unsupervised, float(reliable.float().mean().item()), correct, labels.numel()


def main() -> None:
    args = parse_args()
    validate_args(args)
    set_seed(args.seed)
    random.seed(args.seed)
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

    labeled_dataset, unlabeled_dataset, val_dataset, labeled_records, unlabeled_records = build_datasets(
        args.data_root.resolve(), args.labeled_fraction, args.seed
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
    unlabeled_loader = DataLoader(
        unlabeled_dataset,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed + 1),
        **loader_options,
    )
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_options)

    student = WaveFHRVNetSSL(1, args.num_classes, wavelet="db4").to(device)
    second: WaveFHRVNetSSL | None = None
    discriminator: TemporalMaskDiscriminator | None = None
    adapter: DifferentialFeedbackAdapter | None = None
    if args.method == "dsaf":
        # Keep both students in the same weight basin so residual/EMA parameter
        # aggregation is meaningful; independent augmentations and gradients
        # make their optimization trajectories diverge after initialization.
        second = copy.deepcopy(student).to(device)
        teacher = copy.deepcopy(student).to(device)
        discriminator = TemporalMaskDiscriminator(args.num_classes).to(device)
        trainable_modules: list[nn.Module] = [student, second]
    else:
        teacher = copy.deepcopy(student).to(device)
        adapter = DifferentialFeedbackAdapter(num_classes=args.num_classes).to(device)
        trainable_modules = [student, adapter]
    teacher.requires_grad_(False).eval()

    optimizer = torch.optim.Adam(
        parameters_of(trainable_modules),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        fused=True,
    )
    discriminator_optimizer: torch.optim.Optimizer | None = None
    if discriminator is not None:
        discriminator_optimizer = torch.optim.Adam(
            discriminator.parameters(), lr=args.dsaf_discriminator_lr, fused=True
        )
    dice_loss = DiceLoss().to(device)
    cross_entropy = nn.CrossEntropyLoss().to(device)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and amp_dtype == torch.float16)
    best_path = output_dir / f"model_{args.method}_best.pt"
    start_epoch = 1
    resumed_best_val = -1.0
    if args.resume is not None:
        checkpoint = torch.load(args.resume.resolve(), map_location="cpu", weights_only=False)
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        student.load_state_dict(state_dict)
        teacher.load_state_dict(state_dict)
        if second is not None:
            second.load_state_dict(state_dict)
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        resumed_best_val = float(
            checkpoint.get("val_mean_dice", checkpoint.get("val_macro_dice", -1.0))
        )
        print(
            f"Resumed standard model weights from {args.resume.resolve()} | "
            f"next epoch {start_epoch} | prior best {resumed_best_val:.4f}",
            flush=True,
        )

    history_path = output_dir / ("history_resume.csv" if args.resume else "history.csv")
    with history_path.open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerow(
            [
                "epoch", "total_loss", "unsupervised_loss", "discriminator_loss",
                "unsupervised_scale", "accepted_fraction", "labeled_accuracy",
                "val_loss", "val_accuracy", "val_macro_dice", "val_dice_0",
                "val_dice_1", "val_dice_2", "val_boundary_f1", "epoch_seconds",
                "peak_gpu_gib",
            ]
        )

    print(
        f"Method {args.method.upper()} | labeled {len(labeled_dataset)} segments / "
        f"{labeled_records} records | unlabeled {len(unlabeled_dataset)} / "
        f"{unlabeled_records} | validation {len(val_dataset)} | test untouched",
        flush=True,
    )
    best_val_dice = resumed_best_val
    epochs_without_improvement = 0
    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats(device)
        for module in trainable_modules:
            module.train()
        labeled_iterator = infinite_batches(labeled_loader)
        total_sum = unsupervised_sum = coverage_sum = discriminator_sum = 0.0
        correct = points = processed = 0
        if epoch <= args.warmup_epochs:
            unsupervised_scale = 0.0
        else:
            unsupervised_scale = args.unsupervised_weight * sigmoid_rampup(
                epoch - args.warmup_epochs, args.rampup_epochs
            )

        for batch_index, unlabeled_batch in enumerate(unlabeled_loader, start=1):
            labeled_batch = next(labeled_iterator)
            labeled_signals = labeled_batch["fhrs"].to(device, non_blocking=True)
            labels = labeled_batch["labels"].to(device, non_blocking=True)
            unlabeled_signals = unlabeled_batch["fhrs"].to(device, non_blocking=True)

            discriminator_value = 0.0
            if (
                args.method == "dsaf"
                and unsupervised_scale > 0.0
                and discriminator is not None
                and discriminator_optimizer is not None
                and second is not None
            ):
                discriminator_value = discriminator_update(
                    discriminator, discriminator_optimizer, student, second,
                    labeled_signals, labels, unlabeled_signals, args.num_classes,
                    args.amp, amp_dtype,
                )

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=args.amp):
                if args.method == "dsaf":
                    assert second is not None and discriminator is not None
                    result = dsaf_step(
                        student, second, teacher, discriminator, labeled_signals,
                        labels, unlabeled_signals, dice_loss, cross_entropy,
                        unsupervised_scale, args.confidence,
                        args.dsaf_adversarial_weight, args.dsaf_contrast_weight,
                        args.dsaf_diversity_weight, args.num_classes,
                    )
                else:
                    assert adapter is not None
                    result = dvdf_step(
                        student, teacher, adapter, labeled_signals, labels,
                        unlabeled_signals, dice_loss, cross_entropy,
                        unsupervised_scale, args.confidence,
                        args.dvdf_refinement_weight, args.dvdf_feature_weight,
                    )
                total, unsupervised, coverage, batch_correct, batch_points = result
            if not torch.isfinite(total):
                raise FloatingPointError(
                    f"Non-finite loss at epoch {epoch}, batch {batch_index}"
                )
            if scaler.is_enabled():
                scaler.scale(total).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(parameters_of(trainable_modules), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                total.backward()
                torch.nn.utils.clip_grad_norm_(parameters_of(trainable_modules), 1.0)
                optimizer.step()

            if args.method == "dsaf":
                assert second is not None
                update_ema(student, teacher, args.ema_decay)
            else:
                update_ema(student, teacher, args.ema_decay)

            total_sum += float(total.item())
            unsupervised_sum += float(unsupervised.item())
            coverage_sum += coverage
            discriminator_sum += discriminator_value
            correct += batch_correct
            points += batch_points
            processed += 1
            if batch_index == 1 or batch_index % args.log_interval == 0:
                print(
                    f"Epoch {epoch}/{args.epochs} | batch {batch_index}/{len(unlabeled_loader)} | "
                    f"loss {total_sum / processed:.4f} | unsup {unsupervised_sum / processed:.4f} | "
                    f"scale {unsupervised_scale:.3f} | accepted {100.0 * coverage_sum / processed:.1f}%",
                    flush=True,
                )
            if args.max_train_batches and batch_index >= args.max_train_batches:
                break
        if not processed:
            raise RuntimeError("No training batches were processed")

        validation_model: WaveFHRVNetSSL = teacher
        metrics = validate(
            teacher, val_loader, dice_loss, cross_entropy, device, args.amp,
            amp_dtype, args.num_classes, args.boundary_tolerance,
            args.max_val_batches,
        )
        if args.method == "dsaf":
            assert second is not None
            for candidate in (student, second):
                candidate_metrics = validate(
                    candidate, val_loader, dice_loss, cross_entropy, device,
                    args.amp, amp_dtype, args.num_classes,
                    args.boundary_tolerance, args.max_val_batches,
                )
                if candidate_metrics[2] > metrics[2]:
                    metrics = candidate_metrics
                    validation_model = candidate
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
                    epoch, total_sum / processed, unsupervised_sum / processed,
                    discriminator_sum / processed, unsupervised_scale,
                    coverage_sum / processed, correct / max(1, points), val_loss,
                    val_accuracy, val_dice, *class_dice, boundary_f1,
                    epoch_seconds, peak_gpu_gib,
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
        if epoch >= args.min_epochs and epochs_without_improvement >= args.early_stopping_patience:
            print(f"Early stopping at epoch {epoch}", flush=True)
            break

    print(f"Best validation Macro Dice: {best_val_dice:.4f}", flush=True)
    print(f"Best checkpoint: {best_path}", flush=True)


if __name__ == "__main__":
    main()
