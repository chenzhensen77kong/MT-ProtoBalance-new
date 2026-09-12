"""Evaluate one trusted local checkpoint on one explicitly supplied test split."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from dataset import CTGDataset
from evaluation_metrics import evaluate_one
from ssl_components import WaveFHRVNetSSL
from train_lcu_semi_supervised import collect_paired_split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/evaluation.json"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--boundary-tolerance", type=int, default=8)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--trusted-checkpoint", action="store_true", help="Allow Python pickle only for a checkpoint you created/trust. Never enable for untrusted downloads.")
    args = parser.parse_args()
    if args.batch_size < 1 or args.boundary_tolerance < 0:
        parser.error("batch-size must be positive and boundary-tolerance nonnegative")
    signals, labels = collect_paired_split(args.data_root, "test")
    loader = DataLoader(CTGDataset(signals, labels), batch_size=args.batch_size, num_workers=args.num_workers, shuffle=False)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=not args.trusted_checkpoint)
    if not isinstance(checkpoint, dict):
        raise TypeError("Expected a state dictionary or checkpoint dictionary")
    state = checkpoint.get("model_state_dict", checkpoint.get("teacher_state_dict", checkpoint))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = WaveFHRVNetSSL(1, 3, wavelet="db4")
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    result = evaluate_one(model, loader, device, args.amp and device.type == "cuda", args.boundary_tolerance, 0, 50)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("samples", "accuracy", "macro_dice", "dice", "boundary_f1")}, indent=2))


if __name__ == "__main__":
    main()
