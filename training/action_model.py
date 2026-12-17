"""Streaming screenshot-to-action baseline for GGA trajectories.

This is a deliberately small action model, not the final multimodal LLM. It
exists to make the training loop measurable before attaching Qwen/Gemma
weights. It reads JPEG/JSON pairs directly from tar shards and never loads the
full JSONL dataset into memory.
"""

from __future__ import annotations

import io
import json
import math
import tarfile
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np
from PIL import Image
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, IterableDataset, get_worker_info


TOOLS = (
    "click", "move", "drag", "scroll", "press_key", "hold_keys",
    "key_down", "key_up", "wait", "sequence", "skip",
)
TOOL_TO_ID = {name: i for i, name in enumerate(TOOLS)}
KEYS = (
    "ArrowUp", "ArrowRight", "ArrowDown", "ArrowLeft", "Space", "Enter",
    "w", "a", "s", "d", "r", "e",
)
KEY_TO_ID = {name: i for i, name in enumerate(KEYS)}


def _image_tensor(raw: bytes, size: int) -> Tensor:
    image = Image.open(io.BytesIO(raw)).convert("RGB").resize((size, size))
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def _first_key(params: dict[str, Any]) -> int:
    key = params.get("key")
    if key in KEY_TO_ID:
        return KEY_TO_ID[key]
    keys = params.get("keys") or []
    return KEY_TO_ID.get(keys[0], -1) if keys else -1


def encode_action(row: dict[str, Any]) -> dict[str, Any]:
    """Convert a harness action into fixed-size supervised targets."""
    tool = str(row.get("tool", "skip"))
    params = dict(row.get("params") or {})
    width = max(1, int(row.get("width") or 1))
    height = max(1, int(row.get("height") or 1))
    x = params.get("x")
    y = params.get("y")
    has_point = isinstance(x, (int, float)) and isinstance(y, (int, float))
    duration = params.get("duration_ms", params.get("hold_ms", 200))
    try:
        duration = max(1.0, float(duration))
    except (TypeError, ValueError):
        duration = 200.0
    return {
        "tool_id": TOOL_TO_ID.get(tool, TOOL_TO_ID["skip"]),
        "x": float(x) / width if has_point else 0.0,
        "y": float(y) / height if has_point else 0.0,
        "has_point": has_point,
        "key_id": _first_key(params),
        "duration": min(1.0, math.log1p(duration) / math.log1p(10000.0)),
    }


class TarActionDataset(IterableDataset):
    """Yield one decoded image/action pair per tar member pair.

    Shards are assigned round-robin to DataLoader workers. This is required for
    iterable datasets; otherwise each worker would repeat every sample.
    """

    def __init__(self, shards: Sequence[str | Path], image_size: int = 128,
                 max_samples: int = 0) -> None:
        super().__init__()
        self.shards = [str(Path(s)) for s in shards]
        self.image_size = image_size
        self.max_samples = max_samples

    def _assigned_shards(self) -> list[str]:
        info = get_worker_info()
        if info is None:
            return self.shards
        return self.shards[info.id::info.num_workers]

    def __iter__(self) -> Iterator[dict[str, Any]]:
        yielded = 0
        for shard in self._assigned_shards():
            pending_image: bytes | None = None
            with tarfile.open(shard, mode="r:") as archive:
                for member in archive:
                    if not member.isfile():
                        continue
                    extracted = archive.extractfile(member)
                    if extracted is None:
                        continue
                    payload = extracted.read()
                    if member.name.endswith(".jpg"):
                        pending_image = payload
                        continue
                    if not member.name.endswith(".json") or pending_image is None:
                        continue
                    row = json.loads(payload.decode("utf-8"))
                    target = encode_action(row)
                    yield {
                        "image": _image_tensor(pending_image, self.image_size),
                        "tool": target["tool_id"],
                        "x": target["x"],
                        "y": target["y"],
                        "has_point": target["has_point"],
                        "key": target["key_id"],
                        "duration": target["duration"],
                    }
                    pending_image = None
                    yielded += 1
                    if self.max_samples and yielded >= self.max_samples:
                        return


class ActionCNN(nn.Module):
    """Small multi-head controller used to validate the data/training path."""

    def __init__(self, num_tools: int = len(TOOLS), num_keys: int = len(KEYS)) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(128, 192, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(192, 128), nn.ReLU())
        self.tool = nn.Linear(128, num_tools)
        self.point = nn.Linear(128, 2)
        self.key = nn.Linear(128, num_keys)
        self.duration = nn.Linear(128, 1)

    def forward(self, image: Tensor) -> dict[str, Tensor]:
        hidden = self.head(self.encoder(image))
        return {
            "tool": self.tool(hidden),
            "point": self.point(hidden).sigmoid(),
            "key": self.key(hidden),
            "duration": self.duration(hidden).sigmoid().squeeze(-1),
        }


def action_loss(output: dict[str, Tensor], batch: dict[str, Tensor]) -> Tensor:
    tool_loss = nn.functional.cross_entropy(output["tool"], batch["tool"])
    point_mask = batch["has_point"].bool()
    if point_mask.any():
        point_loss = nn.functional.smooth_l1_loss(
            output["point"][point_mask],
            torch.stack((batch["x"], batch["y"]), dim=1)[point_mask],
        )
    else:
        point_loss = output["point"].sum() * 0.0
    key_mask = batch["key"] >= 0
    if key_mask.any():
        key_loss = nn.functional.cross_entropy(output["key"][key_mask], batch["key"][key_mask])
    else:
        key_loss = output["key"].sum() * 0.0
    duration_loss = nn.functional.mse_loss(output["duration"], batch["duration"])
    return tool_loss + point_loss + 0.5 * key_loss + 0.25 * duration_loss


def _batch_to_device(batch: dict[str, Tensor], device: torch.device) -> dict[str, Tensor]:
    return {key: value.to(device) if isinstance(value, Tensor) else value for key, value in batch.items()}


def run_epoch(model: ActionCNN, loader: DataLoader, optimizer: torch.optim.Optimizer | None,
              device: torch.device, max_batches: int = 0) -> tuple[float, float, int]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    correct = 0
    count = 0
    for batch_index, batch in enumerate(loader):
        batch = _batch_to_device(batch, device)
        output = model(batch["image"])
        loss = action_loss(output, batch)
        if training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        total_loss += float(loss.detach())
        correct += int((output["tool"].argmax(dim=1) == batch["tool"]).sum())
        count += int(batch["tool"].numel())
        if max_batches and batch_index + 1 >= max_batches:
            break
    return total_loss / max(1, batch_index + 1), correct / max(1, count), count


def expand_shards(values: Iterable[str]) -> list[str]:
    paths: list[str] = []
    for value in values:
        path = Path(value)
        if path.is_dir():
            paths.extend(str(p) for p in sorted(path.glob("*.tar")))
        else:
            paths.append(str(path))
    return paths
