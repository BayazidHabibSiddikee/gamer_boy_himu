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
import copy
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from action_model import (GAMES, KEYS, TOOLS, ActionCNN, TarActionDataset,
                          estimate_game_loss_weights, estimate_tool_loss_weights,
                          expand_shards, run_epoch,
                          tool_accuracy_by_game)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-shards", nargs="+", required=True)
    parser.add_argument("--val-shards", nargs="*", default=None)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--games", nargs="*", default=None,
                        help="optional game-id allowlist")
    parser.add_argument("--include-policies", nargs="*", default=None,
                        help="optional collection-policy allowlist")
    parser.add_argument("--exclude-policies", nargs="*", default=["random"],
                        help="collection policies excluded from behavior cloning (default: random)")
    parser.add_argument("--include-policy-versions", nargs="*", default=None,
                        help="optional policy-version allowlist (for example vision_v2)")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--balance-games", action="store_true",
                        help="weight each represented game equally during tool training")
    parser.add_argument("--balance-tools", action="store_true",
                        help="use clipped inverse-frequency tool-loss weights")
    parser.add_argument("--select-by-game", action="store_true",
                        help="select the checkpoint with the best macro validation accuracy by game")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--init-checkpoint", default=None,
                        help="optional compatible checkpoint to fine-tune from")
    parser.add_argument("--init-encoder-checkpoint", default=None,
                        help="optional checkpoint whose encoder replaces the initialized encoder")
    parser.add_argument("--reset-key-head", action="store_true",
                        help="reinitialize the key classifier when label semantics changed")
    parser.add_argument("--save", default="training/outputs/action-cnn.pt")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    print(f"seed={args.seed}")

    device_name = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device_name == "auto":
        device_name = "cpu"
    device = torch.device(device_name)
    train_shards = expand_shards(args.train_shards)
    if not train_shards:
        raise SystemExit("No training tar shards found")
    train_data = TarActionDataset(
        train_shards, args.image_size, args.max_samples, args.games,
        args.include_policies, args.exclude_policies, args.include_policy_versions,
    )
    train_loader = DataLoader(train_data, batch_size=args.batch_size,
                              num_workers=args.workers, drop_last=False)
    game_loss_weights = (estimate_game_loss_weights(train_loader, len(GAMES), args.max_batches)
                         if args.balance_games else None)
    tool_class_weights = (estimate_tool_loss_weights(train_loader, len(TOOLS), args.max_batches)
                          if args.balance_tools else None)
    model = ActionCNN()
    if args.init_checkpoint:
        checkpoint = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        if tuple(checkpoint.get("tools", ())) != tuple(TOOLS):
            raise SystemExit("Initial checkpoint uses a different tool vocabulary")
        if tuple(checkpoint.get("keys", ())) != tuple(KEYS)[:len(checkpoint.get("keys", ()))]:
            raise SystemExit("Initial checkpoint uses an incompatible key vocabulary")
        current = model.state_dict()
        for name, value in checkpoint["model"].items():
            if name not in current:
                continue
            if current[name].shape == value.shape:
                current[name] = value
            elif name in {"key.weight", "key.bias"} and value.shape[1:] == current[name].shape[1:]:
                current[name][:value.shape[0]] = value
        model.load_state_dict(current)
        if args.reset_key_head:
            model.key.reset_parameters()
        print(f"initialized_from={args.init_checkpoint}")
    if args.init_encoder_checkpoint:
        encoder_checkpoint = torch.load(
            args.init_encoder_checkpoint, map_location="cpu", weights_only=False)
        if "encoder" not in encoder_checkpoint.get("model", {}):
            raise SystemExit("Encoder checkpoint does not contain model.encoder")
        model.encoder.load_state_dict(encoder_checkpoint["model"]["encoder"])
        print(f"initialized_encoder_from={args.init_encoder_checkpoint}")
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)

    val_loader = None
    best_epoch = 0
    best_val_loss = None
    best_val_accuracy = None
    best_val_selection = None
    best_state = copy.deepcopy(model.state_dict())
    if args.val_shards:
        val_shards = expand_shards(args.val_shards)
        val_data = TarActionDataset(
            val_shards, args.image_size, args.max_samples, args.games,
            args.include_policies, args.exclude_policies, args.include_policy_versions,
        )
        val_loader = DataLoader(val_data, batch_size=args.batch_size,
                                num_workers=args.workers, drop_last=False)
        best_val_loss, best_val_accuracy, val_count = run_epoch(
            model, val_loader, None, device, args.max_batches)
        best_val_selection = best_val_accuracy
        if args.select_by_game:
            by_game = tool_accuracy_by_game(model, val_loader, device, args.max_batches)
            best_val_selection = sum(c / max(1, n) for c, n in by_game.values()) / max(1, len(by_game))
        print(f"val_epoch=0 val_loss={best_val_loss:.4f} "
              f"val_tool_accuracy={best_val_accuracy:.4f} "
              f"val_selection={best_val_selection:.4f} samples={val_count}")

    for epoch in range(args.epochs):
        loss, accuracy, count = run_epoch(model, train_loader, optimizer, device,
                                          args.max_batches, game_loss_weights,
                                          tool_class_weights)
        print(f"epoch={epoch + 1} train_loss={loss:.4f} tool_accuracy={accuracy:.4f} samples={count}")
        if val_loader is not None:
            val_loss, val_accuracy, val_count = run_epoch(
                model, val_loader, None, device, args.max_batches)
            val_selection = val_accuracy
            if args.select_by_game:
                by_game = tool_accuracy_by_game(model, val_loader, device, args.max_batches)
                val_selection = sum(c / max(1, n) for c, n in by_game.values()) / max(1, len(by_game))
            print(f"val_epoch={epoch + 1} val_loss={val_loss:.4f} "
                  f"val_tool_accuracy={val_accuracy:.4f} "
                  f"val_selection={val_selection:.4f} samples={val_count}")
            if (val_selection > best_val_selection or
                    (val_selection == best_val_selection and val_loss < best_val_loss)):
                best_epoch = epoch + 1
                best_val_loss = val_loss
                best_val_accuracy = val_accuracy
                best_val_selection = val_selection
                best_state = copy.deepcopy(model.state_dict())

    if val_loader is not None:
        model.load_state_dict(best_state)
        print(f"selected_epoch={best_epoch} val_loss={best_val_loss:.4f} "
              f"val_tool_accuracy={best_val_accuracy:.4f} "
              f"val_selection={best_val_selection:.4f}")
        for game, (correct, total) in tool_accuracy_by_game(
                model, val_loader, device, args.max_batches).items():
            print(f"val_game={game} tool_accuracy={correct / max(1, total):.4f} "
                  f"correct={correct} samples={total}")

    output = Path(args.save)
    output.parent.mkdir(parents=True, exist_ok=True)
    from action_model import BUTTONS
    torch.save({"model": model.state_dict(), "tools": TOOLS, "keys": KEYS,
                "buttons": BUTTONS, "games": GAMES, "action_format": 2,
                "image_size": args.image_size, "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
                "best_val_accuracy": best_val_accuracy}, output)
    print(f"saved={output}")


if __name__ == "__main__":
    main()
