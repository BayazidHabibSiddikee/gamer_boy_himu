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
    "w", "a", "s", "d", "r", "e", "q", "z",
)
KEY_TO_ID = {name: i for i, name in enumerate(KEYS)}
BUTTONS = ("left", "right", "middle")
BUTTON_TO_ID = {name: i for i, name in enumerate(BUTTONS)}
GAMES = ("asteroid_capitalist", "blarglike", "cavebots", "off_line", "unknown")
GAME_TO_ID = {name: i for i, name in enumerate(GAMES)}


def _image_tensor(raw: bytes, size: int) -> Tensor:
    image = Image.open(io.BytesIO(raw)).convert("RGB").resize((size, size))
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def _first_key(params: dict[str, Any]) -> int:
    if params.get("steps"):
        params = dict(params["steps"][0] or {})
    key = params.get("key")
    if key in KEY_TO_ID:
        return KEY_TO_ID[key]
    keys = params.get("keys") or []
    return KEY_TO_ID.get(keys[0], -1) if keys else -1


def encode_action(row: dict[str, Any]) -> dict[str, Any]:
    """Convert a harness action into fixed-size supervised targets."""
    tool = str(row.get("tool", "skip"))
    params = dict(row.get("params") or {})
    sequence_step = (dict((params.get("steps") or [{}])[0] or {})
                     if tool == "sequence" else {})
    width = max(1, int(row.get("width") or 1))
    height = max(1, int(row.get("height") or 1))
    target_params = sequence_step if tool == "sequence" else params
    x = target_params.get("x")
    y = target_params.get("y")
    has_point = isinstance(x, (int, float)) and isinstance(y, (int, float))
    duration = target_params.get("duration_ms", params.get("hold_ms", 200))
    try:
        duration = max(1.0, float(duration))
    except (TypeError, ValueError):
        duration = 200.0
    buttons = target_params.get("buttons") or []
    button = target_params.get("button")
    if button is None and buttons:
        button = buttons[0]
    return {
        "tool_id": TOOL_TO_ID.get(tool, TOOL_TO_ID["skip"]),
        "x": float(x) / width if has_point else 0.0,
        "y": float(y) / height if has_point else 0.0,
        "has_point": has_point,
        "key_id": _first_key(params),
        "button_id": BUTTON_TO_ID.get(str(button), -1),
        "duration": min(1.0, math.log1p(duration) / math.log1p(10000.0)),
    }


class TarActionDataset(IterableDataset):
    """Yield one decoded image/action pair per tar member pair.

    Shards are assigned round-robin to DataLoader workers. This is required for
    iterable datasets; otherwise each worker would repeat every sample.
    """

    def __init__(self, shards: Sequence[str | Path], image_size: int = 128,
                 max_samples: int = 0, games: Sequence[str] | None = None,
                 include_policies: Sequence[str] | None = None,
                 exclude_policies: Sequence[str] = ("random",),
                 include_policy_versions: Sequence[str] | None = None,
                 *, num_keys: int = len(KEYS)) -> None:
        super().__init__()
        self.shards = [str(Path(s)) for s in shards]
        self.image_size = image_size
        self.max_samples = max_samples
        self.games = set(games or ())
        self.include_policies = set(include_policies or ())
        self.exclude_policies = set(exclude_policies)
        self.include_policy_versions = set(include_policy_versions or ())
        self.num_keys = num_keys

    def _assigned_shards(self) -> list[str]:
        info = get_worker_info()
        if info is None:
            return self.shards
        return self.shards[info.id::info.num_workers]

    def __iter__(self) -> Iterator[dict[str, Any]]:
        yielded = 0
        for shard in self._assigned_shards():
            # A harness worker can be terminated after opening its next shard
            # but before writing its first sample. Ignore that harmless final
            # artifact instead of aborting an otherwise valid training run.
            try:
                if Path(shard).stat().st_size < 512:
                    continue
            except OSError:
                continue
            pending_image: bytes | None = None
            try:
                archive_context = tarfile.open(shard, mode="r:")
            except (OSError, tarfile.ReadError):
                continue
            with archive_context as archive:
                try:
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
                        try:
                            row = json.loads(payload.decode("utf-8"))
                        except (UnicodeDecodeError, json.JSONDecodeError):
                            pending_image = None
                            continue
                        game_id = str(row.get("game_id") or "unknown")
                        policy = str(row.get("policy") or "unknown")
                        policy_version = str(row.get("policy_version") or "legacy")
                        if self.games and game_id not in self.games:
                            pending_image = None
                            continue
                        if self.include_policies and policy not in self.include_policies:
                            pending_image = None
                            continue
                        if policy in self.exclude_policies:
                            pending_image = None
                            continue
                        if (self.include_policy_versions and
                                policy_version not in self.include_policy_versions):
                            pending_image = None
                            continue
                        target = encode_action(row)
                        yield {
                            "image": _image_tensor(pending_image, self.image_size),
                            "tool": target["tool_id"],
                            "x": target["x"],
                            "y": target["y"],
                            "has_point": target["has_point"],
                            "key": target["key_id"] if target["key_id"] < self.num_keys else -1,
                            "button": target["button_id"],
                            "duration": target["duration"],
                            "game": GAME_TO_ID.get(game_id, GAME_TO_ID["unknown"]),
                            "sample_game": str(row.get("sample_game") or game_id),
                        }
                        pending_image = None
                        yielded += 1
                        if self.max_samples and yielded >= self.max_samples:
                            return
                except (OSError, tarfile.ReadError, EOFError):
                    # A killed harness can leave its last shard truncated.
                    # Keep every complete pair read before the damaged tail.
                    continue


class ActionCNN(nn.Module):
    """Small multi-head controller used to validate the data/training path."""

    def __init__(self, num_tools: int = len(TOOLS), num_keys: int = len(KEYS),
                 num_buttons: int = len(BUTTONS),
                 num_games: int = len(GAMES)) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(128, 192, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.game_embedding = nn.Embedding(num_games, 16)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(192 + 16, 128), nn.ReLU())
        self.tool = nn.Linear(128, num_tools)
        self.point = nn.Linear(128, 2)
        self.has_point = nn.Linear(128, 1)
        self.key = nn.Linear(128, num_keys)
        self.button = nn.Linear(128, num_buttons)
        self.duration = nn.Linear(128, 1)

    def forward(self, image: Tensor, game: Tensor | None = None) -> dict[str, Tensor]:
        visual = self.encoder(image)
        if game is None:
            game = torch.full((image.shape[0],), GAME_TO_ID["unknown"],
                              dtype=torch.long, device=image.device)
        hidden = self.head(torch.cat((visual.flatten(1), self.game_embedding(game)), dim=1))
        return {
            "tool": self.tool(hidden),
            "point": self.point(hidden).sigmoid(),
            "has_point": self.has_point(hidden).squeeze(-1),
            "key": self.key(hidden),
            "button": self.button(hidden),
            "duration": self.duration(hidden).sigmoid().squeeze(-1),
        }


def action_loss(output: dict[str, Tensor], batch: dict[str, Tensor],
                game_loss_weights: Tensor | None = None,
                tool_class_weights: Tensor | None = None) -> Tensor:
    class_weights = (tool_class_weights.to(device=output["tool"].device,
                                           dtype=output["tool"].dtype)
                     if tool_class_weights is not None else None)
    tool_losses = nn.functional.cross_entropy(
        output["tool"], batch["tool"], weight=class_weights, reduction="none")
    if game_loss_weights is None:
        tool_loss = tool_losses.mean()
    else:
        sample_weights = game_loss_weights[batch["game"]].to(
            device=tool_losses.device, dtype=tool_losses.dtype)
        tool_loss = (tool_losses * sample_weights).mean()
    point_mask = batch["has_point"].bool()
    if point_mask.any():
        point_loss = nn.functional.smooth_l1_loss(
            output["point"][point_mask],
            torch.stack((batch["x"], batch["y"]), dim=1).to(
                device=output["point"].device, dtype=output["point"].dtype)[point_mask],
        )
    else:
        point_loss = output["point"].sum() * 0.0
    point_presence_loss = nn.functional.binary_cross_entropy_with_logits(
        output["has_point"], batch["has_point"].float())
    key_mask = batch["key"] >= 0
    if key_mask.any():
        key_loss = nn.functional.cross_entropy(output["key"][key_mask], batch["key"][key_mask])
    else:
        key_loss = output["key"].sum() * 0.0
    button_mask = batch["button"] >= 0
    if button_mask.any():
        button_loss = nn.functional.cross_entropy(
            output["button"][button_mask], batch["button"][button_mask])
    else:
        button_loss = output["button"].sum() * 0.0
    duration_loss = nn.functional.mse_loss(
        output["duration"], batch["duration"].to(
            device=output["duration"].device, dtype=output["duration"].dtype))
    return (tool_loss + point_loss + 0.25 * point_presence_loss +
            0.5 * key_loss + 0.5 * button_loss + 0.25 * duration_loss)


def _batch_to_device(batch: dict[str, Tensor], device: torch.device) -> dict[str, Tensor]:
    return {key: value.to(device) if isinstance(value, Tensor) else value for key, value in batch.items()}


def run_epoch(model: ActionCNN, loader: DataLoader, optimizer: torch.optim.Optimizer | None,
              device: torch.device, max_batches: int = 0,
              game_loss_weights: Tensor | None = None,
              tool_class_weights: Tensor | None = None) -> tuple[float, float, int]:
    training = optimizer is not None
    if game_loss_weights is not None:
        game_loss_weights = game_loss_weights.to(device)
    model.train(training)
    total_loss = 0.0
    correct = 0
    count = 0
    batches = 0
    for batch_index, batch in enumerate(loader):
        batches += 1
        batch = _batch_to_device(batch, device)
        output = model(batch["image"], batch["game"])
        loss = action_loss(output, batch, game_loss_weights, tool_class_weights)
        if training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        total_loss += float(loss.detach())
        correct += int((output["tool"].argmax(dim=1) == batch["tool"]).sum())
        count += int(batch["tool"].numel())
        if max_batches and batch_index + 1 >= max_batches:
            break
    if count == 0:
        raise RuntimeError("No samples survived the shard, game, and policy filters")
    return total_loss / max(1, batches), correct / count, count


@torch.no_grad()
def estimate_tool_loss_weights(loader: DataLoader, num_tools: int,
                               max_batches: int = 0, power: float = 0.5,
                               max_weight: float = 5.0) -> Tensor:
    """Balance rare tool labels without letting tiny classes dominate training."""
    counts = torch.zeros(num_tools, dtype=torch.float64)
    for batch_index, batch in enumerate(loader):
        counts += torch.bincount(batch["tool"], minlength=num_tools).to(torch.float64)
        if max_batches and batch_index + 1 >= max_batches:
            break
    present = counts > 0
    total = counts.sum()
    if total <= 0:
        raise RuntimeError("No training samples survived shard filters")
    weights = torch.zeros(num_tools, dtype=torch.float32)
    weights[present] = (total / counts[present]).pow(power).clamp(max=max_weight).float()
    mean_weight = (weights.double() * counts).sum() / total
    weights[present] /= mean_weight.float()
    print("tool_sample_counts=" + str({TOOLS[i]: int(counts[i]) for i in range(num_tools)}))
    print("tool_loss_weights=" + str({TOOLS[i]: round(float(weights[i]), 4)
                                      for i in range(num_tools) if present[i]}))
    return weights


@torch.no_grad()
def estimate_game_loss_weights(loader: DataLoader, num_games: int,
                               max_batches: int = 0) -> Tensor:
    """Estimate inverse-frequency weights from streamed training labels."""
    counts = torch.zeros(num_games, dtype=torch.float64)
    for batch_index, batch in enumerate(loader):
        counts += torch.bincount(batch["game"], minlength=num_games).to(torch.float64)
        if max_batches and batch_index + 1 >= max_batches:
            break
    present = counts > 0
    if not present.any():
        raise RuntimeError("No training samples survived game/policy filters")
    weights = torch.zeros(num_games, dtype=torch.float32)
    weights[present] = (counts[present].mean() / counts[present]).float()
    print("game_sample_counts=" + str({GAMES[i]: int(counts[i]) for i in range(num_games)}))
    return weights


@torch.no_grad()
def tool_accuracy_by_game(model: ActionCNN, loader: DataLoader,
                          device: torch.device, max_batches: int = 0) -> dict[str, tuple[int, int]]:
    """Return correct/count tool predictions per game for a held-out loader."""
    model.eval()
    stats: dict[str, list[int]] = {}
    for batch_index, batch in enumerate(loader):
        batch = _batch_to_device(batch, device)
        predicted = model(batch["image"], batch["game"])["tool"].argmax(dim=1)
        names = batch.get("sample_game")
        if names is None:
            names = [GAMES[i] if 0 <= i < len(GAMES) else "unknown"
                     for i in batch["game"].tolist()]
        for name, prediction, target in zip(names, predicted.tolist(), batch["tool"].tolist()):
            counts = stats.setdefault(name, [0, 0])
            counts[0] += int(prediction == target)
            counts[1] += 1
        if max_batches and batch_index + 1 >= max_batches:
            break
    return {game: (counts[0], counts[1]) for game, counts in sorted(stats.items())}


def expand_shards(values: Iterable[str]) -> list[str]:
    paths: list[str] = []
    for value in values:
        path = Path(value)
        if path.is_dir():
            paths.extend(str(p) for p in sorted(path.glob("*.tar")))
        else:
            paths.append(str(path))
    return paths
