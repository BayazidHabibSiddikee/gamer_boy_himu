#!/usr/bin/env python3
"""Train the streaming CNN action baseline on GGA tar shards.

Example CPU smoke run:
  python3 training/train_action_model.py \
      --train-shards harvest_out/w0_000023.tar \
      --max-samples 32 --epochs 1 --batch-size 8 --device cpu \
      --save /tmp/gga-action-baseline.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from action_model import KEYS, TOOLS, ActionCNN, TarActionDataset, expand_shards, run_epoch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-shards", nargs="+", required=True)
    parser.add_argument("--val-shards", nargs="*", default=None)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--save", default="training/outputs/action-cnn.pt")
    args = parser.parse_args()

    device_name = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device_name == "auto":
        device_name = "cpu"
    device = torch.device(device_name)
    train_shards = expand_shards(args.train_shards)
    if not train_shards:
        raise SystemExit("No training tar shards found")
    train_data = TarActionDataset(train_shards, args.image_size, args.max_samples)
    train_loader = DataLoader(train_data, batch_size=args.batch_size,
                              num_workers=args.workers, drop_last=False)
    model = ActionCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)

    for epoch in range(args.epochs):
        loss, accuracy, count = run_epoch(model, train_loader, optimizer, device, args.max_batches)
        print(f"epoch={epoch + 1} train_loss={loss:.4f} tool_accuracy={accuracy:.4f} samples={count}")

    if args.val_shards:
        val_shards = expand_shards(args.val_shards)
        val_data = TarActionDataset(val_shards, args.image_size, args.max_samples)
        val_loader = DataLoader(val_data, batch_size=args.batch_size,
                                num_workers=args.workers, drop_last=False)
        loss, accuracy, count = run_epoch(model, val_loader, None, device, args.max_batches)
        print(f"val_loss={loss:.4f} val_tool_accuracy={accuracy:.4f} samples={count}")

    output = Path(args.save)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "tools": TOOLS, "keys": KEYS,
                "image_size": args.image_size}, output)
    print(f"saved={output}")


if __name__ == "__main__":
    main()
