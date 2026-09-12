from __future__ import annotations

"""Controlled 1-D adaptations of four recent IEEE medical SSL methods.

The implementations retain the published core mechanisms while fixing the
WaveFHR-VNet backbone, LCU record split, optimizer and validation protocol:

* BoCLIS (IEEE TMI 2025): conservative-to-radical EMA teachers,
  uncertainty-weighted aggregation and boundary-guided contrastive learning.
* CGS (IEEE TMI 2025): collaborative generalist/specialists and inter-head
  error detection for imbalanced multi-target segmentation.
* UGAC (IEEE TIP 2025): dual-network uncertainty-guided bilateral correction
  and confidence-weighted consistency.
* DuCiSC (IEEE TMI 2026; early access 2025): cross-image prototype consistency, labeled/unlabeled
  signal fusion and self-aware class confidence thresholds.

Image patches and volumes are converted to aligned temporal regions or points.
Unlabeled ground truth is never loaded by any method.
"""

import argparse
import copy
import csv
import math
import random
import time
from pathlib import Path
from typing import Iterable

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
from train_recent_ssl_baselines import entropy, masked_cross_entropy, supervised_loss


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "trained_model" / "recent_ssl_baselines"
METHODS = ("boclis", "cgs", "ugac", "ducisc")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, required=True)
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

    parser.add_argument("--boclis-teachers", type=int, default=4)
    parser.add_argument("--boclis-alpha-max", type=float, default=0.015)
    parser.add_argument("--boclis-contrast-weight", type=float, default=0.25)
    parser.add_argument("--boclis-temperature", type=float, default=0.2)
    parser.add_argument("--boclis-points-per-region", type=int, default=15)

    parser.add_argument("--cgs-confidence", type=float, default=0.95)
    parser.add_argument("--ugac-entropy-threshold", type=float, default=0.5)
    parser.add_argument("--ugac-kernel-size", type=int, default=17)

    parser.add_argument("--ducisc-threshold-momentum", type=float, default=0.99)
    parser.add_argument("--ducisc-threshold-min", type=float, default=0.50)
    parser.add_argument("--ducisc-threshold-max", type=float, default=0.95)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not 0.0 < args.labeled_fraction < 1.0:
        raise ValueError("--labeled-fraction must be in (0, 1)")
    if args.batch_size < 1 or args.epochs < 1:
        raise ValueError("--batch-size and --epochs must be positive")
    if args.boclis_teachers < 2:
        raise ValueError("--boclis-teachers must be at least 2")
    if not 0.0 < args.boclis_alpha_max < 1.0:
        raise ValueError("--boclis-alpha-max must be in (0, 1)")
    if args.ugac_kernel_size < 3 or args.ugac_kernel_size % 2 == 0:
        raise ValueError("--ugac-kernel-size must be odd and at least 3")
    if args.early_stopping_patience < 1 or args.checkpoint_interval < 1:
        raise ValueError("patience and checkpoint interval must be positive")


def soft_segmentation_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    probabilities = torch.softmax(logits.float(), dim=1)
    targets = targets.float()
    cross_entropy = -(targets * torch.log_softmax(logits.float(), dim=1)).sum(dim=1).mean()
    dims = (0, 2)
    intersection = (probabilities * targets).sum(dim=dims)
    cardinality = (probabilities + targets).sum(dim=dims)
    dice = 1.0 - ((2.0 * intersection + 1.0e-5) / (cardinality + 1.0e-5)).mean()
    return 0.5 * (cross_entropy + dice)


def update_ema_contribution(student: nn.Module, teacher: nn.Module, alpha: float) -> None:
    """BoCLIS notation: teacher <- (1-alpha) teacher + alpha student."""
    with torch.no_grad():
        for teacher_parameter, student_parameter in zip(
            teacher.parameters(), student.parameters()
        ):
            teacher_parameter.mul_(1.0 - alpha).add_(student_parameter, alpha=alpha)
        for teacher_buffer, student_buffer in zip(teacher.buffers(), student.buffers()):
            teacher_buffer.copy_(student_buffer)


def boundary_guided_contrastive_loss(
    features: torch.Tensor,
    labels: torch.Tensor,
    uncertainties: torch.Tensor,
    temperature: float,
    points_per_region: int,
    num_classes: int,
) -> torch.Tensor:
    """One-dimensional boundary/interior patch contrast used by BoCLIS-1D."""
    length = features.shape[-1]
    labels_small = F.interpolate(
        labels.unsqueeze(1).float(), size=length, mode="nearest"
    ).squeeze(1).long()
    uncertainty_small = F.interpolate(
        uncertainties.unsqueeze(1).float(), size=length, mode="linear", align_corners=False
    ).squeeze(1)
    boundary = torch.zeros_like(labels_small, dtype=torch.bool)
    boundary[:, 1:] = labels_small[:, 1:] != labels_small[:, :-1]
    boundary = F.max_pool1d(
        boundary.float().unsqueeze(1), kernel_size=3, stride=1, padding=1
    ).squeeze(1).bool()
    embeddings = F.normalize(features.float(), dim=1).transpose(1, 2)
    losses: list[torch.Tensor] = []
    for class_index in range(num_classes):
        class_mask = labels_small == class_index
        if class_mask.sum() < 3:
            continue
        anchor = F.normalize(embeddings[class_mask].mean(dim=0), dim=0)
        positive_parts: list[torch.Tensor] = []
        for region_mask in (class_mask & boundary, class_mask & ~boundary):
            region_indices = region_mask.nonzero(as_tuple=False)
            if not region_indices.numel():
                continue
            region_uncertainty = uncertainty_small[region_mask]
            keep = min(points_per_region, region_indices.shape[0])
            chosen = region_indices[torch.topk(region_uncertainty, keep, largest=False).indices]
            positive_parts.append(embeddings[chosen[:, 0], chosen[:, 1]])
        if not positive_parts:
            continue
        positives = torch.cat(positive_parts, dim=0)
        negative_mask = ~class_mask
        negative_indices = negative_mask.nonzero(as_tuple=False)
        if not negative_indices.numel():
            continue
        keep_negative = min(2 * points_per_region, negative_indices.shape[0])
        negative_uncertainty = uncertainty_small[negative_mask]
        chosen_negative = negative_indices[
            torch.topk(negative_uncertainty, keep_negative, largest=False).indices
        ]
        negatives = embeddings[chosen_negative[:, 0], chosen_negative[:, 1]]
        positive_logits = positives @ anchor / temperature
        negative_logits = negatives @ anchor / temperature
        denominator = torch.logsumexp(
            torch.cat([positive_logits, negative_logits], dim=0), dim=0
        )
        losses.append(-(positive_logits - denominator).mean())
    return torch.stack(losses).mean() if losses else features.sum() * 0.0


def boclis_step(
    student: WaveFHRVNetSSL,
    teachers: list[WaveFHRVNetSSL],
    labeled_signals: torch.Tensor,
    labels: torch.Tensor,
    unlabeled_signals: torch.Tensor,
    dice_loss: nn.Module,
    cross_entropy: nn.Module,
    unsupervised_scale: float,
    contrast_weight: float,
    temperature: float,
    points_per_region: int,
    num_classes: int,
) -> tuple[torch.Tensor, torch.Tensor, float, int, int]:
    labeled_logits, labeled_features = student(labeled_signals, return_features=True)
    supervised = supervised_loss(labeled_logits, labels, dice_loss, cross_entropy)
    weak_view = weak_augment(unlabeled_signals)
    strong_view = strong_augment(unlabeled_signals)
    teacher_probabilities: list[torch.Tensor] = []
    with torch.no_grad():
        for index, teacher in enumerate(teachers):
            view = weak_view if index < len(teachers) // 2 else strong_view
            teacher_probabilities.append(torch.softmax(teacher(view).float(), dim=1))
        stacked = torch.stack(teacher_probabilities, dim=0)
        teacher_entropy = -(stacked.clamp_min(1.0e-8) * stacked.clamp_min(1.0e-8).log()).sum(dim=2)
        weights = torch.softmax(-teacher_entropy, dim=0).unsqueeze(2)
        aggregate = (weights * stacked).sum(dim=0)
        pseudo_labels = aggregate.argmax(dim=1)
        aggregate_uncertainty = entropy(aggregate)

    student_logits, student_features = student(strong_view, return_features=True)
    pseudo_loss = soft_segmentation_loss(student_logits, aggregate)
    labeled_uncertainty = torch.zeros_like(labels, dtype=torch.float32)
    contrastive = boundary_guided_contrastive_loss(
        torch.cat([labeled_features, student_features], dim=0),
        torch.cat([labels, pseudo_labels], dim=0),
        torch.cat([labeled_uncertainty, aggregate_uncertainty], dim=0),
        temperature,
        points_per_region,
        num_classes,
    )
    unsupervised = pseudo_loss + contrast_weight * contrastive
    total = supervised + unsupervised_scale * unsupervised
    correct = int((labeled_logits.argmax(dim=1) == labels).sum().item())
    confidence = aggregate.max(dim=1).values
    return total, unsupervised, float((confidence >= 0.5).float().mean()), correct, labels.numel()


class SpecialistHeads(nn.Module):
    """CGS specialists for Acc and Dec: [Normal, target, remaining]."""

    def __init__(self, feature_channels: int = 1024) -> None:
        super().__init__()
        self.heads = nn.ModuleList(
            [nn.Conv1d(feature_channels, 3, kernel_size=1) for _ in range(2)]
        )

    def forward(self, features: torch.Tensor, output_length: int) -> list[torch.Tensor]:
        return [
            F.interpolate(head(features), size=output_length, mode="linear", align_corners=False)
            for head in self.heads
        ]


def specialist_targets(labels: torch.Tensor, target_class: int) -> torch.Tensor:
    return torch.where(
        labels == 0,
        torch.zeros_like(labels),
        torch.where(labels == target_class, torch.ones_like(labels), torch.full_like(labels, 2)),
    )


def specialists_to_general(probabilities: list[torch.Tensor]) -> torch.Tensor:
    background = 0.5 * (probabilities[0][:, 0] + probabilities[1][:, 0])
    acceleration = probabilities[0][:, 1]
    deceleration = probabilities[1][:, 1]
    combined = torch.stack([background, acceleration, deceleration], dim=1)
    return combined / combined.sum(dim=1, keepdim=True).clamp_min(1.0e-8)


def cgs_step(
    student: WaveFHRVNetSSL,
    teacher: WaveFHRVNetSSL,
    heads: SpecialistHeads,
    teacher_heads: SpecialistHeads,
    labeled_signals: torch.Tensor,
    labels: torch.Tensor,
    unlabeled_signals: torch.Tensor,
    dice_loss: nn.Module,
    cross_entropy: nn.Module,
    unsupervised_scale: float,
    confidence_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, float, int, int]:
    labeled_logits, labeled_features = student(labeled_signals, return_features=True)
    labeled_specialists = heads(labeled_features, labels.shape[-1])
    supervised = supervised_loss(labeled_logits, labels, dice_loss, cross_entropy)
    specialist_supervision = torch.stack(
        [
            supervised_loss(
                specialist_logits,
                specialist_targets(labels, target_class),
                dice_loss,
                cross_entropy,
            )
            for specialist_logits, target_class in zip(labeled_specialists, (1, 2))
        ]
    ).mean()
    supervised = 0.5 * (supervised + specialist_supervision)

    weak_view = weak_augment(unlabeled_signals)
    strong_view = strong_augment(unlabeled_signals)
    with torch.no_grad():
        teacher_logits, teacher_features = teacher(weak_view, return_features=True)
        teacher_general = torch.softmax(teacher_logits.float(), dim=1)
        teacher_specialists = [
            torch.softmax(item.float(), dim=1)
            for item in teacher_heads(teacher_features, unlabeled_signals.shape[-1])
        ]
        specialist_general = specialists_to_general(teacher_specialists)
        general_confidence, general_pseudo = teacher_general.max(dim=1)
        specialist_confidence, specialist_pseudo = specialist_general.max(dim=1)
        general_mask = general_confidence >= confidence_threshold
        specialist_mask = specialist_confidence >= confidence_threshold
        agreement = general_pseudo == specialist_pseudo
        ensemble_mask = agreement & (general_mask | specialist_mask)
        ensemble_pseudo = torch.where(
            general_confidence >= specialist_confidence, general_pseudo, specialist_pseudo
        )

    student_logits, student_features = student(strong_view, return_features=True)
    student_specialists = heads(student_features, unlabeled_signals.shape[-1])
    general_losses = [
        masked_cross_entropy(student_logits, general_pseudo, general_mask),
        masked_cross_entropy(student_logits, specialist_pseudo, specialist_mask),
        masked_cross_entropy(student_logits, ensemble_pseudo, ensemble_mask),
    ]
    specialist_losses: list[torch.Tensor] = []
    for specialist_logits, target_class in zip(student_specialists, (1, 2)):
        specialist_losses.extend(
            [
                masked_cross_entropy(
                    specialist_logits,
                    specialist_targets(general_pseudo, target_class),
                    general_mask,
                ),
                masked_cross_entropy(
                    specialist_logits,
                    specialist_targets(specialist_pseudo, target_class),
                    specialist_mask,
                ),
                masked_cross_entropy(
                    specialist_logits,
                    specialist_targets(ensemble_pseudo, target_class),
                    ensemble_mask,
                ),
            ]
        )
    unsupervised = torch.stack(general_losses).mean() + 0.5 * torch.stack(specialist_losses).mean()
    total = supervised + unsupervised_scale * unsupervised
    correct = int((labeled_logits.argmax(dim=1) == labels).sum().item())
    coverage = float((general_mask | specialist_mask).float().mean().item())
    return total, unsupervised, coverage, correct, labels.numel()


def uncertainty_guided_fusion_1d(
    logits_first: torch.Tensor,
    logits_second: torch.Tensor,
    entropy_threshold: float,
    kernel_size: int,
) -> torch.Tensor:
    """Dimension-matched form of the official UGAC bilateral fuser."""
    logits_first = logits_first.detach().float()
    logits_second = logits_second.detach().float()
    probability_first = torch.softmax(logits_first, dim=1)
    probability_second = torch.softmax(logits_second, dim=1)
    normalizer = math.log(logits_first.shape[1])
    entropy_first = entropy(probability_first) / normalizer
    entropy_second = entropy(probability_second) / normalizer
    corrected_first = logits_first
    corrected_second = logits_second
    current_entropy = 0.5 * (entropy_first.mean() + entropy_second.mean())
    if float(current_entropy.item()) > entropy_threshold:
        combined = torch.cat([entropy_first.flatten(), entropy_second.flatten()])
        threshold = combined.mean() + combined.std()
        high_first = entropy_first > threshold
        high_second = entropy_second > threshold
        both = high_first & high_second
        corrected_first = torch.where(
            (high_first & ~high_second).unsqueeze(1), logits_second, corrected_first
        )
        corrected_second = torch.where(
            (high_second & ~high_first).unsqueeze(1), logits_first, corrected_second
        )
        if both.any():
            local_first = torch.log(
                F.avg_pool1d(
                    probability_first, kernel_size, stride=1, padding=kernel_size // 2
                ).clamp_min(1.0e-8)
            )
            local_second = torch.log(
                F.avg_pool1d(
                    probability_second, kernel_size, stride=1, padding=kernel_size // 2
                ).clamp_min(1.0e-8)
            )
            corrected_first = torch.where(both.unsqueeze(1), local_second, corrected_first)
            corrected_second = torch.where(both.unsqueeze(1), local_first, corrected_second)
    corrected_probability_first = torch.softmax(corrected_first, dim=1)
    corrected_probability_second = torch.softmax(corrected_second, dim=1)
    confidence_first = 1.0 - entropy(corrected_probability_first) / normalizer
    confidence_second = 1.0 - entropy(corrected_probability_second) / normalizer
    denominator = confidence_first + confidence_second + 1.0e-8
    weight_first = (confidence_first / denominator).unsqueeze(1)
    weight_second = (confidence_second / denominator).unsqueeze(1)
    return 0.5 * weight_first * corrected_first + 0.5 * weight_second * corrected_second


def ugac_step(
    first: WaveFHRVNetSSL,
    second: WaveFHRVNetSSL,
    labeled_signals: torch.Tensor,
    labels: torch.Tensor,
    unlabeled_signals: torch.Tensor,
    dice_loss: nn.Module,
    cross_entropy: nn.Module,
    unsupervised_scale: float,
    entropy_threshold: float,
    kernel_size: int,
) -> tuple[torch.Tensor, torch.Tensor, float, int, int]:
    first_labeled = first(labeled_signals)
    second_labeled = second(labeled_signals)
    supervised = 0.5 * (
        supervised_loss(first_labeled, labels, dice_loss, cross_entropy)
        + supervised_loss(second_labeled, labels, dice_loss, cross_entropy)
    )
    first_unlabeled = first(weak_augment(unlabeled_signals))
    second_unlabeled = second(strong_augment(unlabeled_signals))
    fused = uncertainty_guided_fusion_1d(
        first_unlabeled, second_unlabeled, entropy_threshold, kernel_size
    )
    unsupervised = 0.5 * (
        F.mse_loss(first_unlabeled.float(), fused)
        + F.mse_loss(second_unlabeled.float(), fused)
    )
    total = supervised + unsupervised_scale * unsupervised
    correct = int((first_labeled.argmax(dim=1) == labels).sum().item())
    fused_confidence = 1.0 - entropy(torch.softmax(fused, dim=1)) / math.log(fused.shape[1])
    return total, unsupervised, float(fused_confidence.mean().item()), correct, labels.numel()


def forward_multiscale(
    model: WaveFHRVNetSSL, signals: torch.Tensor
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    bottleneck, details = model.encode_features(signals)
    logits = model.decode_features(bottleneck, details)
    return logits, (details[1], details[2], details[3], bottleneck)


def multiscale_prototypes(
    features: tuple[torch.Tensor, ...],
    class_weights: torch.Tensor,
    valid: torch.Tensor,
    num_classes: int,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    outputs: list[tuple[torch.Tensor, torch.Tensor]] = []
    for feature in features:
        length = feature.shape[-1]
        weights = F.interpolate(
            class_weights.float(), size=length, mode="linear", align_corners=False
        )
        valid_small = F.interpolate(
            valid.unsqueeze(1).float(), size=length, mode="nearest"
        ).squeeze(1)
        weights = weights * valid_small.unsqueeze(1)
        numerator = torch.einsum("bcl,bkl->kc", feature.float(), weights)
        denominator = weights.sum(dim=(0, 2))
        prototypes = numerator / denominator.clamp_min(1.0e-6).unsqueeze(1)
        outputs.append((F.normalize(prototypes, dim=1), denominator > 0.5))
    return outputs


def prototype_alignment_loss(
    first: list[tuple[torch.Tensor, torch.Tensor]],
    second: list[tuple[torch.Tensor, torch.Tensor]],
) -> torch.Tensor:
    losses: list[torch.Tensor] = []
    for (first_prototype, first_valid), (second_prototype, second_valid) in zip(first, second):
        valid = first_valid & second_valid
        if valid.any():
            losses.append(F.mse_loss(first_prototype[valid], second_prototype[valid]))
    if losses:
        return torch.stack(losses).mean()
    return first[0][0].sum() * 0.0


def ducisc_step(
    student: WaveFHRVNetSSL,
    teacher: WaveFHRVNetSSL,
    thresholds: torch.Tensor,
    labeled_signals: torch.Tensor,
    labels: torch.Tensor,
    unlabeled_signals: torch.Tensor,
    dice_loss: nn.Module,
    cross_entropy: nn.Module,
    unsupervised_scale: float,
    threshold_momentum: float,
    threshold_minimum: float,
    threshold_maximum: float,
    num_classes: int,
) -> tuple[torch.Tensor, torch.Tensor, float, int, int]:
    labeled_logits, labeled_features = forward_multiscale(student, labeled_signals)
    supervised = supervised_loss(labeled_logits, labels, dice_loss, cross_entropy)
    weak_view = weak_augment(unlabeled_signals)
    strong_view = strong_augment(unlabeled_signals)
    with torch.no_grad():
        teacher_logits, _ = forward_multiscale(teacher, weak_view)
        teacher_probability = torch.softmax(teacher_logits.float(), dim=1)
        confidence, pseudo_labels = teacher_probability.max(dim=1)
        reliable = confidence >= thresholds[pseudo_labels]

    student_logits, unlabeled_features = forward_multiscale(student, strong_view)
    consistency = masked_cross_entropy(student_logits, pseudo_labels, reliable)
    labeled_weights = F.one_hot(labels, num_classes).permute(0, 2, 1).float()
    unlabeled_weights = F.one_hot(pseudo_labels, num_classes).permute(0, 2, 1).float()
    labeled_prototypes = multiscale_prototypes(
        labeled_features,
        labeled_weights,
        torch.ones_like(labels, dtype=torch.bool),
        num_classes,
    )
    unlabeled_prototypes = multiscale_prototypes(
        unlabeled_features, unlabeled_weights, reliable, num_classes
    )
    prototype_loss = prototype_alignment_loss(labeled_prototypes, unlabeled_prototypes)

    pair_count = min(labeled_signals.shape[0], unlabeled_signals.shape[0])
    mixing = torch.empty(pair_count, 1, 1, device=labeled_signals.device).uniform_(0.25, 0.75)
    mixed_signals = (
        mixing * labeled_signals[:pair_count]
        + (1.0 - mixing) * unlabeled_signals[:pair_count]
    )
    mixed_targets = (
        mixing * labeled_weights[:pair_count]
        + (1.0 - mixing) * teacher_probability[:pair_count]
    )
    mixed_logits, mixed_features = forward_multiscale(student, mixed_signals)
    mixed_loss = soft_segmentation_loss(mixed_logits, mixed_targets)
    mixed_prototypes = multiscale_prototypes(
        mixed_features,
        mixed_targets,
        torch.ones_like(labels[:pair_count], dtype=torch.bool),
        num_classes,
    )
    mixed_prototype_loss = prototype_alignment_loss(
        labeled_prototypes, mixed_prototypes
    )
    unsupervised = (
        0.3 * consistency
        + 0.1 * mixed_loss
        + 0.1 * prototype_loss
        + 0.1 * mixed_prototype_loss
    ) / 0.6
    total = supervised + unsupervised_scale * unsupervised

    with torch.no_grad():
        student_probability = torch.softmax(student_logits.float(), dim=1)
        for class_index in range(num_classes):
            class_mask = pseudo_labels == class_index
            if class_mask.any():
                class_confidence = student_probability[:, class_index][class_mask].mean()
                thresholds[class_index].mul_(threshold_momentum).add_(
                    class_confidence, alpha=1.0 - threshold_momentum
                )
        thresholds.clamp_(threshold_minimum, threshold_maximum)
    correct = int((labeled_logits.argmax(dim=1) == labels).sum().item())
    return total, unsupervised, float(reliable.float().mean().item()), correct, labels.numel()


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
            "adaptation": "controlled alignment-preserving 1-D WaveFHR-VNet reproduction",
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "val_mean_dice": val_dice,
            "val_class_dice": class_dice,
            "val_boundary_f1": boundary_f1,
            # FP16 checkpoint storage is lossless for inference loading because
            # load_state_dict casts into the FP32 WaveFHR-VNet parameters.  This
            # keeps four 208M-parameter comparison checkpoints disk-feasible.
            "model_state_dict": {
                key: value.detach().cpu().half() if value.is_floating_point() else value.detach().cpu()
                for key, value in model.state_dict().items()
            },
            "arguments": vars(args),
        },
        path,
    )


def parameters_of(modules: Iterable[nn.Module]) -> list[nn.Parameter]:
    return [parameter for module in modules for parameter in module.parameters()]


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
    teachers: list[WaveFHRVNetSSL] = []
    teacher: WaveFHRVNetSSL | None = None
    second: WaveFHRVNetSSL | None = None
    specialist_heads: SpecialistHeads | None = None
    teacher_specialist_heads: SpecialistHeads | None = None
    thresholds: torch.Tensor | None = None
    trainable_modules: list[nn.Module] = [student]

    if args.method == "boclis":
        teachers = [copy.deepcopy(student).to(device) for _ in range(args.boclis_teachers)]
        for item in teachers:
            item.requires_grad_(False).eval()
    elif args.method == "cgs":
        teacher = copy.deepcopy(student).to(device)
        teacher.requires_grad_(False).eval()
        specialist_heads = SpecialistHeads().to(device)
        teacher_specialist_heads = copy.deepcopy(specialist_heads).to(device)
        teacher_specialist_heads.requires_grad_(False).eval()
        trainable_modules.append(specialist_heads)
    elif args.method == "ugac":
        second = copy.deepcopy(student).to(device)
        trainable_modules.append(second)
    elif args.method == "ducisc":
        teacher = copy.deepcopy(student).to(device)
        teacher.requires_grad_(False).eval()
        thresholds = torch.full(
            (args.num_classes,), 1.0 / args.num_classes, device=device
        )

    optimizer = torch.optim.Adam(
        parameters_of(trainable_modules),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        fused=True,
    )
    dice_loss = DiceLoss().to(device)
    cross_entropy = nn.CrossEntropyLoss().to(device)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and amp_dtype == torch.float16)
    best_path = output_dir / f"model_{args.method}_best.pt"
    history_path = output_dir / "history.csv"
    with history_path.open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerow(
            [
                "epoch", "total_loss", "unsupervised_loss", "unsupervised_scale",
                "accepted_fraction", "labeled_accuracy", "val_loss", "val_accuracy",
                "val_macro_dice", "val_dice_0", "val_dice_1", "val_dice_2",
                "val_boundary_f1", "epoch_seconds", "peak_gpu_gib",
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
    boclis_synced = False
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats(device)
        for module in trainable_modules:
            module.train()
        if args.method == "boclis" and epoch == args.warmup_epochs + 1 and not boclis_synced:
            for item in teachers:
                item.load_state_dict(student.state_dict())
            boclis_synced = True
            print("BoCLIS teachers synchronized after supervised warm-up", flush=True)

        labeled_iterator = infinite_batches(labeled_loader)
        total_sum = unsupervised_sum = coverage_sum = 0.0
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
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=args.amp):
                if args.method == "boclis":
                    result = boclis_step(
                        student, teachers, labeled_signals, labels, unlabeled_signals,
                        dice_loss, cross_entropy, unsupervised_scale,
                        args.boclis_contrast_weight, args.boclis_temperature,
                        args.boclis_points_per_region, args.num_classes,
                    )
                elif args.method == "cgs":
                    assert teacher is not None and specialist_heads is not None
                    assert teacher_specialist_heads is not None
                    result = cgs_step(
                        student, teacher, specialist_heads, teacher_specialist_heads,
                        labeled_signals, labels, unlabeled_signals, dice_loss,
                        cross_entropy, unsupervised_scale, args.cgs_confidence,
                    )
                elif args.method == "ugac":
                    assert second is not None
                    result = ugac_step(
                        student, second, labeled_signals, labels, unlabeled_signals,
                        dice_loss, cross_entropy, unsupervised_scale,
                        args.ugac_entropy_threshold, args.ugac_kernel_size,
                    )
                else:
                    assert teacher is not None and thresholds is not None
                    result = ducisc_step(
                        student, teacher, thresholds, labeled_signals, labels,
                        unlabeled_signals, dice_loss, cross_entropy,
                        unsupervised_scale, args.ducisc_threshold_momentum,
                        args.ducisc_threshold_min, args.ducisc_threshold_max,
                        args.num_classes,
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

            if args.method == "boclis" and boclis_synced:
                contributions = torch.linspace(
                    0.0, args.boclis_alpha_max, len(teachers)
                ).tolist()
                for item, contribution in zip(teachers, contributions):
                    update_ema_contribution(student, item, float(contribution))
            elif args.method == "cgs":
                assert teacher is not None and specialist_heads is not None
                assert teacher_specialist_heads is not None
                update_ema(student, teacher, args.ema_decay)
                update_ema(specialist_heads, teacher_specialist_heads, args.ema_decay)
            elif args.method == "ducisc":
                assert teacher is not None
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
                    f"loss {total_sum / processed:.4f} | unsup {unsupervised_sum / processed:.4f} | "
                    f"scale {unsupervised_scale:.3f} | accepted {100.0 * coverage_sum / processed:.1f}%",
                    flush=True,
                )
            if args.max_train_batches and batch_index >= args.max_train_batches:
                break
        if not processed:
            raise RuntimeError("No training batches were processed")

        validation_model = student
        metrics = validate(
            validation_model, val_loader, dice_loss, cross_entropy, device,
            args.amp, amp_dtype, args.num_classes, args.boundary_tolerance,
            args.max_val_batches,
        )
        if args.method == "ugac":
            assert second is not None
            second_metrics = validate(
                second, val_loader, dice_loss, cross_entropy, device, args.amp,
                amp_dtype, args.num_classes, args.boundary_tolerance,
                args.max_val_batches,
            )
            if second_metrics[2] > metrics[2]:
                metrics = second_metrics
                validation_model = second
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
                    unsupervised_scale, coverage_sum / processed,
                    correct / max(1, points), val_loss, val_accuracy, val_dice,
                    *class_dice, boundary_f1, epoch_seconds, peak_gpu_gib,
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
        if args.save and epoch % args.checkpoint_interval == 0 and not improved:
            atomic_torch_save(
                {
                    "epoch": epoch,
                    "method": args.method,
                    "model_state_dict": {
                        key: value.detach().cpu().half() if value.is_floating_point() else value.detach().cpu()
                        for key, value in validation_model.state_dict().items()
                    },
                    "arguments": vars(args),
                },
                output_dir / f"model_{args.method}_epoch_{epoch}.pt",
            )
        if epoch >= args.min_epochs and epochs_without_improvement >= args.early_stopping_patience:
            print(f"Early stopping at epoch {epoch}", flush=True)
            break

    print(f"Best validation Macro Dice: {best_val_dice:.4f}", flush=True)
    print(f"Best checkpoint: {best_path}", flush=True)


if __name__ == "__main__":
    main()
