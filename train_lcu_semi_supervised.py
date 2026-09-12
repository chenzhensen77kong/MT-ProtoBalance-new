from __future__ import annotations

import argparse
import copy
import csv
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from dataset import CTGDataset
from loss import DiceLoss
from WaveFHR_VNet import UNet


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "LCU_DB-66"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "trained_model" / "LCU_DB-66-semi-supervised"


class UnlabeledCTGDataset(Dataset):
    """Load only FHR signals; labels for these records are never read."""

    def __init__(self, signal_paths: list[Path]) -> None:
        self.signal_paths = signal_paths
        self.signals = []
        for path in signal_paths:
            signal = np.load(path).astype(np.float32, copy=False) / 255.0
            if signal.shape != (4800,):
                raise ValueError(f"Expected signal shape (4800,), got {signal.shape}: {path}")
            self.signals.append(signal)

    def __len__(self) -> int:
        return len(self.signals)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        signal = torch.from_numpy(self.signals[index]).reshape(1, 4800)
        return {"fhrs": signal}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Mean Teacher semi-supervised training for WaveFHR-VNet."
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--labeled-fraction", type=float, default=0.20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--num-classes", type=int, default=3)
    parser.add_argument("--confidence-threshold", type=float, default=0.80)
    parser.add_argument("--unsupervised-weight", type=float, default=1.0)
    parser.add_argument("--rampup-epochs", type=int, default=10)
    parser.add_argument("--ema-decay", type=float, default=0.99)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=200)
    parser.add_argument("--log-interval", type=int, default=25)
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=5,
        help="Save the large resumable checkpoint every N epochs (default: 5).",
    )
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=0,
        help="Stop after this many unimproved validation epochs; 0 disables it.",
    )
    parser.add_argument("--min-epochs", type=int, default=0)
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use CUDA mixed precision (enabled by default).",
    )
    parser.add_argument(
        "--save",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save best weights and a resumable checkpoint (enabled by default).",
    )
    parser.add_argument(
        "--max-train-batches",
        type=int,
        default=0,
        help="Limit batches for a smoke test; 0 uses the full training split.",
    )
    parser.add_argument(
        "--max-val-batches",
        type=int,
        default=0,
        help="Limit validation batches for a smoke test; 0 uses the full split.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not 0.0 < args.labeled_fraction < 1.0:
        raise ValueError("--labeled-fraction must be strictly between 0 and 1.")
    if not 0.0 <= args.confidence_threshold <= 1.0:
        raise ValueError("--confidence-threshold must be between 0 and 1.")
    if not 0.0 <= args.ema_decay < 1.0:
        raise ValueError("--ema-decay must be in [0, 1).")
    if args.num_classes < 2:
        raise ValueError("--num-classes must be at least 2.")
    if args.checkpoint_interval < 1:
        raise ValueError("--checkpoint-interval must be at least 1.")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def record_id(path: Path) -> str:
    """Keep every segment from one record in the same labeled/unlabeled group."""
    stem = path.stem
    if "_seg" in stem:
        return stem.split("_seg", maxsplit=1)[0]

    # GMU/JNU/SMU use ``<record_id>_<segment_number>.npy`` instead of
    # LCU's ``<record_id>_seg<segment_number>.npy``.  Treat the final numeric
    # token as the segment index so no recording can occur in both the labeled
    # and unlabeled subsets.
    record_stem, separator, segment_token = stem.rpartition("_")
    if separator and segment_token.isdigit():
        return record_stem
    return stem


def collect_paired_split(data_root: Path, split: str) -> tuple[list[Path], list[Path]]:
    signal_dir = data_root / f"{split}_sigs"
    label_dir = data_root / f"{split}_labels"
    if not signal_dir.is_dir() or not label_dir.is_dir():
        raise FileNotFoundError(
            f"Missing {split} directories: {signal_dir} and/or {label_dir}"
        )

    signals = sorted(signal_dir.glob("*.npy"))
    labels_by_name = {path.name: path for path in label_dir.glob("*.npy")}
    missing = [path.name for path in signals if path.name not in labels_by_name]
    if missing:
        raise ValueError(f"Missing {len(missing)} labels; first missing file: {missing[0]}")
    if not signals:
        raise ValueError(f"No .npy signals found in {signal_dir}")
    labels = [labels_by_name[path.name] for path in signals]
    return signals, labels


def split_labeled_records(
    signal_paths: list[Path], labeled_fraction: float, seed: int
) -> tuple[list[Path], list[Path]]:
    grouped: dict[str, list[Path]] = {}
    for path in signal_paths:
        grouped.setdefault(record_id(path), []).append(path)

    record_names = sorted(grouped)
    rng = random.Random(seed)
    rng.shuffle(record_names)
    labeled_record_count = max(1, round(len(record_names) * labeled_fraction))
    labeled_record_count = min(labeled_record_count, len(record_names) - 1)
    labeled_records = set(record_names[:labeled_record_count])

    labeled = [path for path in signal_paths if record_id(path) in labeled_records]
    unlabeled = [path for path in signal_paths if record_id(path) not in labeled_records]
    return labeled, unlabeled


def build_datasets(
    data_root: Path, labeled_fraction: float, seed: int
) -> tuple[CTGDataset, UnlabeledCTGDataset, CTGDataset, int, int]:
    train_signals, train_labels = collect_paired_split(data_root, "train")
    val_signals, val_labels = collect_paired_split(data_root, "val")
    label_by_name = {path.name: path for path in train_labels}

    labeled_signals, unlabeled_signals = split_labeled_records(
        train_signals, labeled_fraction, seed
    )
    labeled_labels = [label_by_name[path.name] for path in labeled_signals]
    labeled_records = len({record_id(path) for path in labeled_signals})
    unlabeled_records = len({record_id(path) for path in unlabeled_signals})

    labeled_dataset = CTGDataset(
        [str(path) for path in labeled_signals],
        [str(path) for path in labeled_labels],
    )
    unlabeled_dataset = UnlabeledCTGDataset(unlabeled_signals)
    val_dataset = CTGDataset(
        [str(path) for path in val_signals],
        [str(path) for path in val_labels],
    )
    return (
        labeled_dataset,
        unlabeled_dataset,
        val_dataset,
        labeled_records,
        unlabeled_records,
    )


def weak_augment(signals: torch.Tensor) -> torch.Tensor:
    batch_size = signals.shape[0]
    scale = torch.empty(batch_size, 1, 1, device=signals.device).uniform_(0.95, 1.05)
    augmented = signals * scale
    augmented = augmented + torch.randn_like(augmented) * 0.005
    return augmented.clamp_(0.0, 1.0)


def strong_augment(signals: torch.Tensor) -> torch.Tensor:
    batch_size, _, length = signals.shape
    scale = torch.empty(batch_size, 1, 1, device=signals.device).uniform_(0.85, 1.15)
    augmented = signals * scale
    augmented = augmented + torch.randn_like(augmented) * 0.02

    for index in range(batch_size):
        if torch.rand((), device=signals.device) < 0.7:
            mask_length = int(
                torch.randint(48, 241, (1,), device=signals.device).item()
            )
            start = int(
                torch.randint(
                    0, length - mask_length + 1, (1,), device=signals.device
                ).item()
            )
            augmented[index, :, start : start + mask_length] = 0.0
    return augmented.clamp_(0.0, 1.0)


def sigmoid_rampup(epoch: int, rampup_epochs: int) -> float:
    if rampup_epochs <= 0:
        return 1.0
    progress = float(np.clip(epoch / rampup_epochs, 0.0, 1.0))
    return math.exp(-5.0 * (1.0 - progress) ** 2)


def infinite_batches(dataloader: DataLoader):
    """Repeat a DataLoader without caching an entire pass in memory."""
    while True:
        yield from dataloader


@torch.no_grad()
def update_ema(student: nn.Module, teacher: nn.Module, decay: float) -> None:
    for teacher_parameter, student_parameter in zip(
        teacher.parameters(), student.parameters(), strict=True
    ):
        teacher_parameter.mul_(decay).add_(student_parameter, alpha=1.0 - decay)

    for teacher_buffer, student_buffer in zip(
        teacher.buffers(), student.buffers(), strict=True
    ):
        if torch.is_floating_point(teacher_buffer):
            teacher_buffer.mul_(decay).add_(student_buffer, alpha=1.0 - decay)
        else:
            teacher_buffer.copy_(student_buffer)


def masked_consistency_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    confidence_threshold: float,
) -> tuple[torch.Tensor, float]:
    teacher_probabilities = torch.softmax(teacher_logits.float(), dim=1)
    confidence, pseudo_labels = teacher_probabilities.max(dim=1)
    confidence_mask = confidence >= confidence_threshold
    point_losses = F.cross_entropy(student_logits.float(), pseudo_labels, reduction="none")
    if confidence_mask.any():
        loss = point_losses[confidence_mask].mean()
    else:
        loss = student_logits.sum() * 0.0
    return loss, confidence_mask.float().mean().item()


@torch.no_grad()
def validate(
    model: nn.Module,
    dataloader: DataLoader,
    dice_loss: nn.Module,
    cross_entropy: nn.Module,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    max_batches: int,
) -> tuple[float, float]:
    model.eval()
    loss_sum = 0.0
    sample_count = 0
    correct = 0
    point_count = 0

    for batch_index, batch in enumerate(dataloader, start=1):
        fhrs = batch["fhrs"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_enabled):
            predictions = model(fhrs)
            loss = 0.5 * dice_loss(predictions, labels) + 0.5 * cross_entropy(
                predictions, labels
            )

        batch_size = labels.shape[0]
        loss_sum += loss.item() * batch_size
        sample_count += batch_size
        correct += (predictions.argmax(dim=1) == labels).sum().item()
        point_count += labels.numel()
        if max_batches and batch_index >= max_batches:
            break

    return loss_sum / sample_count, correct / point_count


def atomic_torch_save(payload: object, path: Path) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary_path)
    temporary_path.replace(path)


def main() -> None:
    args = parse_args()
    validate_args(args)
    set_seed(args.seed)
    data_root = args.data_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the WaveFHR-VNet Mean Teacher setup.")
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

    generator = torch.Generator().manual_seed(args.seed)
    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": True,
        "persistent_workers": args.num_workers > 0,
    }
    labeled_loader = DataLoader(
        labeled_dataset, shuffle=True, generator=generator, **loader_options
    )
    unlabeled_loader = DataLoader(
        unlabeled_dataset, shuffle=True, generator=generator, **loader_options
    )
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_options)

    student = UNet(1, args.num_classes, wavelet="db4").to(device)
    teacher = copy.deepcopy(student).to(device)
    teacher.eval()
    teacher.requires_grad_(False)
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
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    restored_patience = False
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        student.load_state_dict(checkpoint["student_state_dict"])
        teacher.load_state_dict(checkpoint["teacher_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if scaler.is_enabled() and checkpoint.get("scaler_state_dict"):
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        start_epoch = int(checkpoint["epoch"])
        best_val_loss = float(checkpoint["best_val_loss"])
        if "epochs_without_improvement" in checkpoint:
            epochs_without_improvement = int(checkpoint["epochs_without_improvement"])
            restored_patience = True
        print(f"Resumed from {args.resume} at epoch {start_epoch}", flush=True)

    history_path = output_dir / "history.csv"
    if start_epoch == 0:
        with history_path.open("w", newline="", encoding="utf-8") as history_file:
            csv.writer(history_file).writerow(
                [
                    "epoch",
                    "supervised_loss",
                    "unsupervised_loss",
                    "pseudo_label_coverage",
                    "labeled_train_accuracy",
                    "val_loss",
                    "val_accuracy",
                    "epoch_seconds",
                ]
            )
    elif not restored_patience and history_path.is_file():
        with history_path.open("r", newline="", encoding="utf-8") as history_file:
            completed_rows = [
                row
                for row in csv.DictReader(history_file)
                if row.get("epoch") and int(row["epoch"]) <= start_epoch
            ]
        if completed_rows:
            best_row = min(completed_rows, key=lambda row: float(row["val_loss"]))
            epochs_without_improvement = start_epoch - int(best_row["epoch"])

    print(f"Data root: {data_root}", flush=True)
    print(
        f"Labeled: {len(labeled_dataset)} segments from {labeled_record_count} records | "
        f"Unlabeled: {len(unlabeled_dataset)} segments from {unlabeled_record_count} records | "
        f"Validation: {len(val_dataset)} segments",
        flush=True,
    )
    print(
        f"Student/teacher: {torch.cuda.get_device_name(0)} | batch size {args.batch_size} | "
        f"confidence >= {args.confidence_threshold:.2f} | AMP {args.amp} ({amp_dtype})",
        flush=True,
    )
    print(f"Output directory: {output_dir}", flush=True)

    for epoch_index in range(start_epoch, args.epochs):
        epoch_start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats(device)
        student.train()
        teacher.eval()
        labeled_iterator = infinite_batches(labeled_loader)
        supervised_sum = 0.0
        unsupervised_sum = 0.0
        coverage_sum = 0.0
        correct = 0
        point_count = 0
        processed_batches = 0
        unsupervised_weight = args.unsupervised_weight * sigmoid_rampup(
            epoch_index + 1, args.rampup_epochs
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
                teacher_logits = teacher(weak_signals)

            with torch.autocast(device.type, dtype=amp_dtype, enabled=args.amp):
                labeled_logits = student(labeled_signals)
                strong_logits = student(strong_signals)
                supervised_loss = 0.5 * dice_loss(
                    labeled_logits, labels
                ) + 0.5 * cross_entropy(labeled_logits, labels)
                unsupervised_loss, pseudo_coverage = masked_consistency_loss(
                    strong_logits,
                    teacher_logits,
                    args.confidence_threshold,
                )
                total_loss = supervised_loss + unsupervised_weight * unsupervised_loss

            if scaler.is_enabled():
                scaler.scale(total_loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                total_loss.backward()
                optimizer.step()
            update_ema(student, teacher, args.ema_decay)

            supervised_sum += supervised_loss.item()
            unsupervised_sum += unsupervised_loss.item()
            coverage_sum += pseudo_coverage
            correct += (labeled_logits.argmax(dim=1) == labels).sum().item()
            point_count += labels.numel()
            processed_batches += 1

            if batch_index == 1 or batch_index % args.log_interval == 0:
                print(
                    f"Epoch {epoch_index + 1}/{args.epochs} | "
                    f"batch {batch_index}/{len(unlabeled_loader)} | "
                    f"sup {supervised_sum / processed_batches:.4f} | "
                    f"unsup {unsupervised_sum / processed_batches:.4f} "
                    f"(weight {unsupervised_weight:.3f}) | "
                    f"coverage {100.0 * coverage_sum / processed_batches:.1f}% | "
                    f"labeled acc {100.0 * correct / point_count:.2f}%",
                    flush=True,
                )

            if args.max_train_batches and batch_index >= args.max_train_batches:
                break

        if processed_batches == 0:
            raise RuntimeError("No semi-supervised training batches were processed.")

        val_loss, val_accuracy = validate(
            teacher,
            val_loader,
            dice_loss,
            cross_entropy,
            device,
            args.amp,
            amp_dtype,
            args.max_val_batches,
        )
        epoch_seconds = time.perf_counter() - epoch_start
        peak_memory_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
        mean_supervised_loss = supervised_sum / processed_batches
        mean_unsupervised_loss = unsupervised_sum / processed_batches
        mean_coverage = coverage_sum / processed_batches
        labeled_accuracy = correct / point_count

        print(
            f"Epoch {epoch_index + 1}/{args.epochs} complete | "
            f"sup {mean_supervised_loss:.4f} | unsup {mean_unsupervised_loss:.4f} | "
            f"coverage {100.0 * mean_coverage:.1f}% | "
            f"labeled acc {100.0 * labeled_accuracy:.2f}% | "
            f"teacher val loss {val_loss:.4f}, acc {100.0 * val_accuracy:.2f}% | "
            f"{epoch_seconds:.1f}s | peak GPU memory {peak_memory_gb:.2f} GiB",
            flush=True,
        )

        with history_path.open("a", newline="", encoding="utf-8") as history_file:
            csv.writer(history_file).writerow(
                [
                    epoch_index + 1,
                    mean_supervised_loss,
                    mean_unsupervised_loss,
                    mean_coverage,
                    labeled_accuracy,
                    val_loss,
                    val_accuracy,
                    epoch_seconds,
                ]
            )

        is_new_best = val_loss < best_val_loss
        if is_new_best:
            best_val_loss = val_loss
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if args.save:
            if is_new_best:
                atomic_torch_save(
                    teacher.state_dict(), output_dir / "model_LCU_semi_teacher_best.pt"
                )
                print(f"Saved new best EMA teacher (val loss {val_loss:.4f})", flush=True)

            should_save_checkpoint = (
                (epoch_index + 1) % args.checkpoint_interval == 0
                or epoch_index + 1 == args.epochs
            )
            if should_save_checkpoint:
                checkpoint = {
                    "epoch": epoch_index + 1,
                    "best_val_loss": best_val_loss,
                    "epochs_without_improvement": epochs_without_improvement,
                    "student_state_dict": student.state_dict(),
                    "teacher_state_dict": teacher.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scaler_state_dict": (
                        scaler.state_dict() if scaler.is_enabled() else None
                    ),
                    "arguments": vars(args),
                }
                atomic_torch_save(checkpoint, output_dir / "last_checkpoint.pt")
                print(
                    f"Saved resumable checkpoint at epoch {epoch_index + 1}",
                    flush=True,
                )

        if (
            args.early_stopping_patience > 0
            and epoch_index + 1 >= args.min_epochs
            and epochs_without_improvement >= args.early_stopping_patience
        ):
            print(
                f"Early stopping at epoch {epoch_index + 1}: no validation-loss "
                f"improvement for {epochs_without_improvement} epochs.",
                flush=True,
            )
            break

    print(f"Training finished. Best teacher validation loss: {best_val_loss:.4f}", flush=True)


if __name__ == "__main__":
    main()
