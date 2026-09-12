"""Unmodified global-confusion and boundary metrics from the experiments."""
from __future__ import annotations
import time
from typing import Any
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from loss import DiceLoss

def safe_ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def evaluate_one(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_enabled: bool,
    boundary_tolerance: int,
    max_batches: int,
    log_interval: int,
) -> dict[str, Any]:
    dice_loss = DiceLoss()
    cross_entropy = nn.CrossEntropyLoss()
    confusion = torch.zeros((3, 3), dtype=torch.int64)
    loss_sum = 0.0
    sample_count = 0
    matched_predicted_boundaries = 0
    predicted_boundary_count = 0
    matched_target_boundaries = 0
    target_boundary_count = 0
    started = time.perf_counter()

    with torch.inference_mode():
        for batch_index, batch in enumerate(loader, start=1):
            signals = batch["fhrs"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=amp_enabled,
            ):
                logits = model(signals)
                loss = 0.5 * dice_loss(logits, labels) + 0.5 * cross_entropy(
                    logits, labels
                )

            predictions = logits.argmax(dim=1)
            batch_size = labels.shape[0]
            loss_sum += float(loss.item()) * batch_size
            sample_count += batch_size

            flat_indices = (labels * 3 + predictions).reshape(-1)
            confusion += torch.bincount(
                flat_indices, minlength=9
            ).reshape(3, 3).cpu()

            predicted_boundary = torch.zeros_like(predictions, dtype=torch.bool)
            target_boundary = torch.zeros_like(labels, dtype=torch.bool)
            predicted_boundary[:, 1:] = predictions[:, 1:] != predictions[:, :-1]
            target_boundary[:, 1:] = labels[:, 1:] != labels[:, :-1]
            width = 2 * boundary_tolerance + 1
            dilated_predicted = F.max_pool1d(
                predicted_boundary.float().unsqueeze(1),
                kernel_size=width,
                stride=1,
                padding=boundary_tolerance,
            ).squeeze(1).bool()
            dilated_target = F.max_pool1d(
                target_boundary.float().unsqueeze(1),
                kernel_size=width,
                stride=1,
                padding=boundary_tolerance,
            ).squeeze(1).bool()
            matched_predicted_boundaries += int(
                (predicted_boundary & dilated_target).sum().item()
            )
            predicted_boundary_count += int(predicted_boundary.sum().item())
            matched_target_boundaries += int(
                (target_boundary & dilated_predicted).sum().item()
            )
            target_boundary_count += int(target_boundary.sum().item())

            if log_interval and batch_index % log_interval == 0:
                print(
                    f"  batch {batch_index}/{len(loader)} "
                    f"({sample_count} segments, {time.perf_counter() - started:.1f}s)",
                    flush=True,
                )
            if max_batches and batch_index >= max_batches:
                break

    matrix = confusion.numpy().astype(np.int64)
    true_counts = matrix.sum(axis=1)
    predicted_counts = matrix.sum(axis=0)
    true_positive = np.diag(matrix)
    total_points = int(matrix.sum())
    accuracy = safe_ratio(float(true_positive.sum()), float(total_points))

    dice: list[float] = []
    iou: list[float] = []
    precision: list[float] = []
    recall: list[float] = []
    point_f1: list[float] = []
    for class_index in range(3):
        tp = float(true_positive[class_index])
        fp = float(predicted_counts[class_index] - true_positive[class_index])
        fn = float(true_counts[class_index] - true_positive[class_index])
        class_precision = safe_ratio(tp, tp + fp)
        class_recall = safe_ratio(tp, tp + fn)
        precision.append(class_precision)
        recall.append(class_recall)
        point_f1.append(
            safe_ratio(2.0 * class_precision * class_recall, class_precision + class_recall)
        )
        dice.append(safe_ratio(2.0 * tp, 2.0 * tp + fp + fn))
        iou.append(safe_ratio(tp, tp + fp + fn))

    boundary_precision = safe_ratio(
        matched_predicted_boundaries, predicted_boundary_count
    )
    boundary_recall = safe_ratio(matched_target_boundaries, target_boundary_count)
    boundary_f1 = safe_ratio(
        2.0 * boundary_precision * boundary_recall,
        boundary_precision + boundary_recall,
    )

    return {
        "samples": sample_count,
        "points": total_points,
        "loss": loss_sum / sample_count,
        "accuracy": accuracy,
        "macro_dice": float(np.mean(dice)),
        "macro_iou": float(np.mean(iou)),
        "macro_point_f1": float(np.mean(point_f1)),
        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "point_f1": point_f1,
        "class_counts": true_counts.tolist(),
        "class_priors": (true_counts / total_points).tolist(),
        "confusion_matrix": matrix.tolist(),
        "boundary_precision": boundary_precision,
        "boundary_recall": boundary_recall,
        "boundary_f1": boundary_f1,
        "seconds": time.perf_counter() - started,
    }
