"""Self-supervised visual pretraining on intact GGA frames.

The large harvested corpus is collected with random actions, so its actions are
not policy labels. This script uses only image identity and two augmented
views. The resulting encoder can initialize the small action CNN before it is
fine-tuned on curated, progress-producing trajectories.
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from action_model import ActionCNN, BUTTONS, GAMES, KEYS, TOOLS, TarActionDataset


def view_batch(images: torch.Tensor) -> torch.Tensor:
    """Apply mild per-image affine and photometric changes on the active device."""
    batch = images.shape[0]
    device = images.device
    scale = torch.empty(batch, device=device).uniform_(0.84, 1.0)
    tx = torch.empty(batch, device=device).uniform_(-0.08, 0.08)
    ty = torch.empty(batch, device=device).uniform_(-0.08, 0.08)
    theta = torch.zeros(batch, 2, 3, device=device)
    theta[:, 0, 0] = scale
    theta[:, 1, 1] = scale
    theta[:, 0, 2] = tx
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, images.shape, align_corners=False)
    view = F.grid_sample(images, grid, mode="bilinear", padding_mode="border",
                         align_corners=False)

    brightness = torch.empty(batch, 1, 1, 1, device=device).uniform_(0.82, 1.18)
    contrast = torch.empty(batch, 1, 1, 1, device=device).uniform_(0.82, 1.18)
    means = view.mean(dim=(1, 2, 3), keepdim=True)
    view = (view - means) * contrast + means
    view = view * brightness
    if torch.rand((), device=device) < 0.12:
        gray = view.mean(dim=1, keepdim=True)
        view = view * 0.65 + gray * 0.35
    return view.clamp_(0.0, 1.0)


class ContrastiveEncoder(nn.Module):
    def __init__(self, encoder: nn.Module) -> None:
        super().__init__()
        self.encoder = encoder
        self.projector = nn.Sequential(
            nn.Linear(192, 256), nn.BatchNorm1d(256), nn.ReLU(inplace=True),
            nn.Linear(256, 128),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.encoder(images).flatten(1)
        return self.projector(features)


def vicreg_loss(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Invariance + variance/covariance regularization, without false negatives."""
    invariance = F.mse_loss(left, right)
    left_centered = left - left.mean(dim=0)
    right_centered = right - right.mean(dim=0)
    left_std = torch.sqrt(left_centered.var(dim=0, unbiased=False) + 1e-4)
    right_std = torch.sqrt(right_centered.var(dim=0, unbiased=False) + 1e-4)
    variance = (F.relu(1.0 - left_std).mean() + F.relu(1.0 - right_std).mean())

    batch, dimensions = left.shape
    left_cov = left_centered.T @ left_centered / max(1, batch - 1)
    right_cov = right_centered.T @ right_centered / max(1, batch - 1)
    off_diagonal = ~torch.eye(dimensions, dtype=torch.bool, device=left.device)
    covariance = (left_cov[off_diagonal].square().sum() +
                  right_cov[off_diagonal].square().sum()) / dimensions
    return 25.0 * invariance + 25.0 * variance + covariance


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards", nargs="+", required=True,
                        help="tar shards or glob patterns from the audited corpus")
    parser.add_argument("--save", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=96)
    parser.add_argument("--max-samples", type=int, default=0,
                        help="per worker; 0 streams every intact image/action pair")
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--seed", type=int, default=417)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is not available")
    shards = sorted({path for pattern in args.shards
                     for path in glob.glob(pattern, recursive=True)})
    if not shards:
        raise SystemExit("No tar shards matched --shards")

    dataset = TarActionDataset(
        shards, image_size=args.image_size, max_samples=args.max_samples,
        exclude_policies=(),
    )
    loader = DataLoader(
        dataset, batch_size=args.batch_size, num_workers=args.workers,
        pin_memory=args.device.startswith("cuda"), drop_last=True,
        persistent_workers=args.workers > 0,
    )
    base = ActionCNN()
    model = ContrastiveEncoder(base.encoder).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                 weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=args.device.startswith("cuda"))
    started = time.monotonic()
    model.train()
    batches_seen = 0

    for epoch in range(args.epochs):
        loss_sum = 0.0
        samples = 0
        for batch in loader:
            images = batch["image"].to(args.device, non_blocking=True)
            first, second = view_batch(images), view_batch(images)
            optimizer.zero_grad(set_to_none=True)
            amp_context = (torch.autocast(device_type="cuda", dtype=torch.float16)
                           if args.device.startswith("cuda") else contextlib.nullcontext())
            with amp_context:
                z1, z2 = model(first), model(second)
                loss = vicreg_loss(z1, z2)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.detach()) * len(images)
            samples += len(images)
            batches_seen += 1
            if batches_seen % 100 == 0:
                print(f"epoch={epoch + 1} batches={batches_seen} samples={samples} "
                      f"loss={loss_sum / max(1, samples):.4f} "
                      f"elapsed_s={time.monotonic() - started:.0f}", flush=True)
        if samples == 0:
            raise SystemExit("No intact image/action pairs were read from the shards")
        print(f"epoch={epoch + 1} samples={samples} "
              f"loss={loss_sum / samples:.4f}", flush=True)

    model_state = base.state_dict()
    model_state["encoder"] = {
        key: value.detach().cpu() for key, value in model.encoder.state_dict().items()
    }
    args.save.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model_state,
        "tools": TOOLS,
        "keys": KEYS,
        "buttons": BUTTONS,
        "games": GAMES,
        "action_format": 2,
        "image_size": args.image_size,
        "pretraining": "vicreg_two_views",
        "epochs": args.epochs,
        "samples_per_epoch": samples,
        "seed": args.seed,
    }, args.save)
    print(f"saved={args.save} samples_per_epoch={samples} "
          f"elapsed_s={time.monotonic() - started:.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
