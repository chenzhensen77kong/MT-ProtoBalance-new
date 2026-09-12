"""Shared wavelet model, temporal prototypes, and validation.

Extracted without changing function bodies from the original experiment code.
The training algorithm is defined in train_lcu_mean_teacher_protobalance.py.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from WaveFHR_VNet import UNet

class WaveFHRVNetSSL(UNet):
    """Expose the bottleneck so two complementary feature views share one encoder."""

    def encode_features(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        x1 = self.inc(x)
        x1_down, x1_detail = self.down1(x1)
        x1_detail = self.CBAM_1(x1_detail)

        x2_down, x2_detail = self.down2(x1_down)
        x2_detail = self.CBAM_2(x2_detail)

        x3_down, x3_detail = self.down3(x2_down)
        x3_detail = self.CBAM_3(x3_detail)

        x4_down, x4_detail = self.down4(x3_down)
        x4_detail = self.CBAM_4(x4_detail)
        bottleneck = self.vit(x4_down)
        return bottleneck, (x1_detail, x2_detail, x3_detail, x4_detail)

    def decode_features(
        self, bottleneck: torch.Tensor, details: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        x1_detail, x2_detail, x3_detail, x4_detail = details
        x = self.up1(bottleneck, x4_detail)
        x = self.up2(x, x3_detail)
        x = self.up3(x, x2_detail)
        x = self.up4(x, x1_detail)
        return self.outc(x)

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        bottleneck, details = self.encode_features(x)
        logits = self.decode_features(bottleneck, details)
        if return_features:
            return logits, bottleneck
        return logits


class TemporalPrototypeBank(nn.Module):
    """EMA prototypes with a class-stratified temporal contrastive objective."""

    def __init__(
        self, num_classes: int, feature_dim: int, momentum: float, temperature: float
    ) -> None:
        super().__init__()
        self.momentum = momentum
        self.temperature = temperature
        self.register_buffer("prototypes", torch.zeros(num_classes, feature_dim))
        self.register_buffer(
            "initialized", torch.zeros(num_classes, dtype=torch.bool)
        )

    @torch.no_grad()
    def _update_class(self, class_index: int, feature_mean: torch.Tensor) -> None:
        feature_mean = F.normalize(feature_mean.float(), dim=0)
        if self.initialized[class_index]:
            self.prototypes[class_index].mul_(self.momentum).add_(
                feature_mean, alpha=1.0 - self.momentum
            )
            self.prototypes[class_index].copy_(
                F.normalize(self.prototypes[class_index], dim=0)
            )
        else:
            self.prototypes[class_index].copy_(feature_mean)
            self.initialized[class_index] = True

    @torch.no_grad()
    def update_from_labels(
        self, features: torch.Tensor, labels: torch.Tensor
    ) -> None:
        feature_length = features.shape[-1]
        temporal_labels = F.interpolate(
            labels.unsqueeze(1).float(), size=feature_length, mode="nearest"
        ).squeeze(1).long()
        normalized = F.normalize(features.detach().float(), dim=1)
        flattened = normalized.permute(0, 2, 1).reshape(-1, normalized.shape[1])
        flattened_labels = temporal_labels.reshape(-1)
        for class_index in range(self.prototypes.shape[0]):
            selected = flattened[flattened_labels == class_index]
            if selected.numel():
                self._update_class(class_index, selected.mean(dim=0))

    @torch.no_grad()
    def update_from_unlabeled(
        self,
        features: torch.Tensor,
        probabilities: torch.Tensor,
        thresholds: torch.Tensor,
    ) -> None:
        feature_length = features.shape[-1]
        temporal_probabilities = F.adaptive_avg_pool1d(
            probabilities.detach().float(), feature_length
        )
        confidence, pseudo_labels = temporal_probabilities.max(dim=1)
        high_confidence = confidence >= thresholds[pseudo_labels]
        normalized = F.normalize(features.detach().float(), dim=1)
        flattened = normalized.permute(0, 2, 1).reshape(-1, normalized.shape[1])
        flattened_labels = pseudo_labels.reshape(-1)
        flattened_high = high_confidence.reshape(-1)
        for class_index in range(self.prototypes.shape[0]):
            selected = flattened[
                flattened_high & (flattened_labels == class_index)
            ]
            if selected.numel():
                self._update_class(class_index, selected.mean(dim=0))

    def contrastive_loss(
        self,
        student_features: torch.Tensor,
        teacher_probabilities: torch.Tensor,
        thresholds: torch.Tensor,
        samples_per_class: int,
    ) -> torch.Tensor:
        if self.initialized.sum() < 2:
            return student_features.sum() * 0.0

        feature_length = student_features.shape[-1]
        temporal_probabilities = F.adaptive_avg_pool1d(
            teacher_probabilities.detach().float(), feature_length
        )
        confidence, pseudo_labels = temporal_probabilities.max(dim=1)
        high_confidence = confidence >= thresholds[pseudo_labels]
        normalized = F.normalize(student_features.float(), dim=1)
        flattened = normalized.permute(0, 2, 1).reshape(-1, normalized.shape[1])
        flattened_labels = pseudo_labels.reshape(-1)
        flattened_high = high_confidence.reshape(-1)

        class_losses: list[torch.Tensor] = []
        prototype_logits_mask = ~self.initialized
        for class_index in range(self.prototypes.shape[0]):
            if not self.initialized[class_index]:
                continue
            candidate_indices = torch.nonzero(
                flattened_high & (flattened_labels == class_index), as_tuple=False
            ).flatten()
            if candidate_indices.numel() == 0:
                continue
            if candidate_indices.numel() > samples_per_class:
                order = torch.randperm(
                    candidate_indices.numel(), device=candidate_indices.device
                )[:samples_per_class]
                candidate_indices = candidate_indices[order]

            logits = (
                flattened[candidate_indices] @ self.prototypes.detach().T
            ) / self.temperature
            logits[:, prototype_logits_mask] = -1.0e4
            targets = torch.full(
                (candidate_indices.numel(),),
                class_index,
                device=logits.device,
                dtype=torch.long,
            )
            class_losses.append(F.cross_entropy(logits, targets))

        if not class_losses:
            return student_features.sum() * 0.0
        # Averaging per class implements stratified rather than frequency-weighted sampling.
        return torch.stack(class_losses).mean()


@torch.no_grad()
def validate(
    model: nn.Module,
    dataloader: DataLoader,
    dice_loss: nn.Module,
    cross_entropy: nn.Module,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    num_classes: int,
    boundary_tolerance: int,
    max_batches: int,
) -> tuple[float, float, float, list[float], float]:
    model.eval()
    loss_sum = 0.0
    sample_count = 0
    correct = 0
    point_count = 0
    intersections = torch.zeros(num_classes, dtype=torch.float64)
    predicted_counts = torch.zeros(num_classes, dtype=torch.float64)
    target_counts = torch.zeros(num_classes, dtype=torch.float64)
    matched_predicted_boundaries = 0
    predicted_boundary_count = 0
    matched_target_boundaries = 0
    target_boundary_count = 0

    for batch_index, batch in enumerate(dataloader, start=1):
        signals = batch["fhrs"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_enabled):
            logits = model(signals)
            loss = 0.5 * dice_loss(logits, labels) + 0.5 * cross_entropy(
                logits, labels
            )
        predictions = logits.argmax(dim=1)
        batch_size = labels.shape[0]
        loss_sum += loss.item() * batch_size
        sample_count += batch_size
        correct += (predictions == labels).sum().item()
        point_count += labels.numel()
        for class_index in range(num_classes):
            predicted_class = predictions == class_index
            target_class = labels == class_index
            intersections[class_index] += (predicted_class & target_class).sum().item()
            predicted_counts[class_index] += predicted_class.sum().item()
            target_counts[class_index] += target_class.sum().item()

        predicted_boundary = torch.zeros_like(predictions, dtype=torch.bool)
        target_boundary = torch.zeros_like(labels, dtype=torch.bool)
        predicted_boundary[:, 1:] = predictions[:, 1:] != predictions[:, :-1]
        target_boundary[:, 1:] = labels[:, 1:] != labels[:, :-1]
        tolerance_width = 2 * boundary_tolerance + 1
        dilated_predicted = F.max_pool1d(
            predicted_boundary.float().unsqueeze(1),
            kernel_size=tolerance_width,
            stride=1,
            padding=boundary_tolerance,
        ).squeeze(1).bool()
        dilated_target = F.max_pool1d(
            target_boundary.float().unsqueeze(1),
            kernel_size=tolerance_width,
            stride=1,
            padding=boundary_tolerance,
        ).squeeze(1).bool()
        matched_predicted_boundaries += (predicted_boundary & dilated_target).sum().item()
        predicted_boundary_count += predicted_boundary.sum().item()
        matched_target_boundaries += (target_boundary & dilated_predicted).sum().item()
        target_boundary_count += target_boundary.sum().item()
        if max_batches and batch_index >= max_batches:
            break

    class_dice = (
        (2.0 * intersections + 1.0e-6)
        / (predicted_counts + target_counts + 1.0e-6)
    )
    boundary_precision = matched_predicted_boundaries / max(1, predicted_boundary_count)
    boundary_recall = matched_target_boundaries / max(1, target_boundary_count)
    boundary_f1 = (
        2.0 * boundary_precision * boundary_recall
        / max(1.0e-12, boundary_precision + boundary_recall)
    )
    return (
        loss_sum / sample_count,
        correct / point_count,
        class_dice.mean().item(),
        class_dice.tolist(),
        boundary_f1,
    )
