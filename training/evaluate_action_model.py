"""Evaluate a saved action checkpoint on independent trajectory shards."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from action_model import (ActionCNN, KEYS, TOOLS, TarActionDataset,
                          expand_shards, run_epoch, tool_accuracy_by_game)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--shards", nargs="+", required=True)
    parser.add_argument("--games", nargs="*", default=None)
    parser.add_argument("--include-policies", nargs="*", default=None)
    parser.add_argument("--exclude-policies", nargs="*", default=[])
    parser.add_argument("--image-size", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device_name = (("cuda" if torch.cuda.is_available() else "cpu")
                   if args.device == "auto" else args.device)
    device = torch.device(device_name)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if tuple(checkpoint.get("tools", ())) != tuple(TOOLS):
        raise SystemExit("Checkpoint tool vocabulary differs from this evaluator")
    keys = tuple(checkpoint.get("keys", ()))
    if not keys or keys != KEYS[:len(keys)]:
        raise SystemExit("Checkpoint key vocabulary differs from this evaluator")
    if len(keys) < len(KEYS):
        print(f"Older checkpoint. Ignoring {KEYS[len(keys):]} in key loss only.")
    model = ActionCNN(num_keys=len(keys))
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()

    dataset = TarActionDataset(
        expand_shards(args.shards), image_size=args.image_size, games=args.games,
        include_policies=args.include_policies,
        exclude_policies=args.exclude_policies,
        num_keys=len(keys),
    )
    loader = DataLoader(dataset, batch_size=args.batch_size,
                        num_workers=args.workers, drop_last=False)
    loss, accuracy, samples = run_epoch(model, loader, None, device, args.max_batches)
    print(f"samples={samples} tool_accuracy={accuracy:.6f} loss={loss:.6f}")
    for game, (correct, count) in tool_accuracy_by_game(
            model, loader, device, args.max_batches).items():
        print(f"game={game} correct={correct} samples={count} "
              f"tool_accuracy={correct / max(1, count):.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
