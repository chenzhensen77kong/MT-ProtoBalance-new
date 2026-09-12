from __future__ import annotations

import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import CTGDataset
from loss import DiceLoss
from WaveFHR_VNet import UNet


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "LCU_DB-66"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "trained_model" / "LCU_DB-66"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train WaveFHR-VNet on LCU-DB-66.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=200)
    parser.add_argument("--log-interval", type=int, default=25)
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
        help="Use CUDA automatic mixed precision (enabled by default).",
    )
    parser.add_argument(
        "--max-train-batches",
        type=int,
        default=0,
        help="Limit training batches for a smoke test; 0 uses the full split.",
    )
    parser.add_argument(
        "--max-val-batches",
        type=int,
        default=0,
        help="Limit validation batches for a smoke test; 0 uses the full split.",
    )
    parser.add_argument(
        "--save",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save last and best checkpoints (enabled by default).",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def collect_split(data_root: Path, split: str) -> tuple[list[str], list[str]]:
    signal_dir = data_root / f"{split}_sigs"
    label_dir = data_root / f"{split}_labels"
    if not signal_dir.is_dir() or not label_dir.is_dir():
        raise FileNotFoundError(
            f"Missing {split} directories: {signal_dir} and/or {label_dir}"
        )

    signal_paths = sorted(signal_dir.glob("*.npy"))
    label_by_name = {path.name: path for path in label_dir.glob("*.npy")}
    missing_labels = [path.name for path in signal_paths if path.name not in label_by_name]
    if missing_labels:
        preview = ", ".join(missing_labels[:5])
        raise ValueError(f"Missing labels for {len(missing_labels)} signals: {preview}")
    if not signal_paths:
        raise ValueError(f"No .npy signals found in {signal_dir}")

    label_paths = [label_by_name[path.name] for path in signal_paths]
    return [str(path) for path in signal_paths], [str(path) for path in label_paths]


def autocast_context(device: torch.device, enabled: bool, dtype: torch.dtype):
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=enabled)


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

    with torch.inference_mode():
        for batch_index, batch in enumerate(dataloader, start=1):
            fhrs = batch["fhrs"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            with autocast_context(device, amp_enabled, amp_dtype):
                predictions = model(fhrs)
                loss = 0.5 * dice_loss(predictions, labels) + 0.5 * cross_entropy(
                    predictions, labels
                )

            batch_size = labels.shape[0]
            loss_sum += loss.item() * batch_size
            sample_count += batch_size
            predicted_classes = predictions.argmax(dim=1)
            correct += (predicted_classes == labels).sum().item()
            point_count += labels.numel()

            if max_batches and batch_index >= max_batches:
                break

    model.train()
    return loss_sum / sample_count, correct / point_count


def atomic_torch_save(payload: object, path: Path) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary_path)
    temporary_path.replace(path)


def main() -> None:
    args = parse_args()
    data_root = args.data_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this 208M-parameter model, but it is unavailable.")
    device = torch.device("cuda:0")
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True

    train_signals, train_labels = collect_split(data_root, "train")
    val_signals, val_labels = collect_split(data_root, "val")
    train_dataset = CTGDataset(train_signals, train_labels)
    val_dataset = CTGDataset(val_signals, val_labels)

    generator = torch.Generator()
    generator.manual_seed(args.seed)
    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": True,
        "persistent_workers": args.num_workers > 0,
    }
    train_loader = DataLoader(
        train_dataset, shuffle=True, generator=generator, **loader_options
    )
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_options)

    model = UNet(1, 3, wavelet="db4").to(device)
    dice_loss = DiceLoss().to(device)
    cross_entropy = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        fused=True,
    )

    amp_enabled = args.amp
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler(
        "cuda", enabled=amp_enabled and amp_dtype == torch.float16
    )

    start_epoch = 0
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    restored_patience = False
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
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
                    "train_loss",
                    "train_accuracy",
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
        f"Train samples: {len(train_dataset)} | Val samples: {len(val_dataset)}",
        flush=True,
    )
    print(
        f"Device: {torch.cuda.get_device_name(0)} | Batch size: {args.batch_size} | "
        f"AMP: {amp_enabled} ({amp_dtype})",
        flush=True,
    )
    print(f"Output directory: {output_dir}", flush=True)

    for epoch_index in range(start_epoch, args.epochs):
        epoch_start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats(device)
        model.train()
        loss_sum = 0.0
        sample_count = 0
        correct = 0
        point_count = 0
        processed_batches = 0

        for batch_index, batch in enumerate(train_loader, start=1):
            fhrs = batch["fhrs"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with autocast_context(device, amp_enabled, amp_dtype):
                predictions = model(fhrs)
                loss = 0.5 * dice_loss(predictions, labels) + 0.5 * cross_entropy(
                    predictions, labels
                )

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            batch_size = labels.shape[0]
            loss_sum += loss.item() * batch_size
            sample_count += batch_size
            predicted_classes = predictions.argmax(dim=1)
            correct += (predicted_classes == labels).sum().item()
            point_count += labels.numel()
            processed_batches += 1

            if batch_index == 1 or batch_index % args.log_interval == 0:
                elapsed = time.perf_counter() - epoch_start
                print(
                    f"Epoch {epoch_index + 1}/{args.epochs} | "
                    f"batch {batch_index}/{len(train_loader)} | "
                    f"loss {loss_sum / sample_count:.4f} | "
                    f"acc {100.0 * correct / point_count:.2f}% | "
                    f"{sample_count / elapsed:.2f} samples/s",
                    flush=True,
                )

            if args.max_train_batches and batch_index >= args.max_train_batches:
                break

        train_loss = loss_sum / sample_count
        train_accuracy = correct / point_count
        val_loss, val_accuracy = validate(
            model,
            val_loader,
            dice_loss,
            cross_entropy,
            device,
            amp_enabled,
            amp_dtype,
            args.max_val_batches,
        )
        epoch_seconds = time.perf_counter() - epoch_start
        peak_memory_gb = torch.cuda.max_memory_allocated(device) / (1024**3)

        print(
            f"Epoch {epoch_index + 1}/{args.epochs} complete | "
            f"train loss {train_loss:.4f}, acc {100.0 * train_accuracy:.2f}% | "
            f"val loss {val_loss:.4f}, acc {100.0 * val_accuracy:.2f}% | "
            f"{epoch_seconds:.1f}s | peak GPU memory {peak_memory_gb:.2f} GiB",
            flush=True,
        )

        with history_path.open("a", newline="", encoding="utf-8") as history_file:
            csv.writer(history_file).writerow(
                [
                    epoch_index + 1,
                    train_loss,
                    train_accuracy,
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
                atomic_torch_save(model.state_dict(), output_dir / "model_LCU_best.pt")
                print(f"Saved new best model (val loss {best_val_loss:.4f})", flush=True)

            checkpoint = {
                "epoch": epoch_index + 1,
                "best_val_loss": best_val_loss,
                "epochs_without_improvement": epochs_without_improvement,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict() if scaler.is_enabled() else None,
                "arguments": vars(args),
            }
            atomic_torch_save(checkpoint, output_dir / "last_checkpoint.pt")

        if processed_batches == 0:
            raise RuntimeError("No training batches were processed.")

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

    print(f"Training finished. Best validation loss: {best_val_loss:.4f}", flush=True)


if __name__ == "__main__":
    main()
