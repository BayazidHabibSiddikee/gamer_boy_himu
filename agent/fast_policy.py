"""Optional runtime for the small supervised action checkpoint.

This is intentionally opt-in. The model is a grounding baseline trained from
harvested actions, so the agent must keep the visual reflex and VLM planner as
stronger fallbacks until an evaluation run shows otherwise.
"""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Any


class FastPolicy:
    def __init__(self, path: str) -> None:
        import torch
        from PIL import Image

        self._torch = torch
        self._Image = Image
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self._device.type == "cpu":
            # Small batch-1 inference is slower when BLAS fans out across every
            # core, especially beside the browser renderer.
            torch.set_num_threads(int(os.getenv("GGA_FAST_POLICY_THREADS", "1")))
        try:
            checkpoint = torch.load(Path(path), map_location=self._device, weights_only=False)
        except TypeError:  # older torch without the weights_only keyword
            checkpoint = torch.load(Path(path), map_location=self._device)
        self._tools = tuple(checkpoint.get("tools", ()))
        self._keys = tuple(checkpoint.get("keys", ()))
        self._buttons = tuple(checkpoint.get("buttons", ()))
        self._action_format = int(checkpoint.get("action_format", 1))
        self._games = tuple(checkpoint.get("games", ("asteroid_capitalist", "blarglike", "cavebots", "off_line", "unknown")))
        self._size = min(int(checkpoint.get("image_size", 128)),
                         int(os.getenv("GGA_FAST_POLICY_IMAGE_SIZE", "96")))
        # Keep this module independent of the training package in the Kaggle
        # submission bundle while matching ActionCNN's layer names exactly.
        from torch import nn
        self._encoder = nn.Sequential(
            nn.Conv2d(3, 32, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(128, 192, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self._game_embedding = nn.Embedding(len(self._games), 16)
        self._head = nn.Sequential(nn.Flatten(), nn.Linear(208, 128), nn.ReLU())
        self._tool = nn.Linear(128, len(self._tools) or 11)
        self._point = nn.Linear(128, 2)
        self._has_point = nn.Linear(128, 1)
        self._key = nn.Linear(128, len(self._keys) or 12)
        self._button = nn.Linear(128, len(self._buttons) or 3)
        self._duration = nn.Linear(128, 1)
        state = checkpoint.get("model", checkpoint)
        own = {
            "encoder": self._encoder,
            "head": self._head,
            "game_embedding": self._game_embedding,
            "tool": self._tool,
            "point": self._point,
            "has_point": self._has_point,
            "key": self._key,
            "button": self._button,
            "duration": self._duration,
        }
        merged = {}
        for name, module in own.items():
            merged.update({f"{name}.{key}": value for key, value in module.state_dict().items()})
        for key, value in state.items():
            if key in merged:
                merged[key] = value
        for name, module in own.items():
            module.load_state_dict({
                key[len(name) + 1:]: value for key, value in merged.items()
                if key.startswith(name + ".")
            })
            module.to(self._device).eval()

    @classmethod
    def from_env(cls) -> "FastPolicy | None":
        path = os.getenv("GGA_FAST_POLICY_PATH", "")
        if not path:
            return None
        try:
            return cls(path)
        except Exception:
            return None

    def _tensor(self, raw: bytes):
        import numpy as np
        image = self._Image.open(io.BytesIO(raw)).convert("RGB").resize((self._size, self._size))
        array = np.asarray(image, dtype=np.float32) / 255.0
        return self._torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(self._device)

    def action(self, raw: bytes | None, offered: set[str], width: int, height: int,
               game_id: str | None = None) -> dict[str, Any] | None:
        if not raw:
            return None
        with self._torch.inference_mode():
            game_index = self._games.index(game_id) if game_id in self._games else self._games.index("unknown")
            game = self._torch.tensor([game_index], dtype=self._torch.long, device=self._device)
            visual = self._encoder(self._tensor(raw))
            hidden = self._head(self._torch.cat((visual.flatten(1), self._game_embedding(game)), dim=1))
            tool_id = int(self._tool(hidden).argmax(dim=1).item())
            point = self._point(hidden).sigmoid()[0].tolist()
            has_point = float(self._has_point(hidden).sigmoid().item()) >= 0.5
            key_id = int(self._key(hidden).argmax(dim=1).item())
            button_id = int(self._button(hidden).argmax(dim=1).item())
            duration = float(self._duration(hidden).sigmoid().item())
        if not self._tools:
            return None
        name = self._tools[min(tool_id, len(self._tools) - 1)]
        if name not in offered:
            return None
        if name == "sequence":
            if self._action_format < 2:
                return None
            duration_ms = int(round((10001 ** duration) - 1))
            step: dict[str, Any] = {"duration_ms": min(10000, max(1, duration_ms))}
            if self._keys:
                step["keys"] = [self._keys[min(key_id, len(self._keys) - 1)]]
            if self._buttons:
                step["buttons"] = [self._buttons[min(button_id, len(self._buttons) - 1)]]
            if has_point:
                step["x"] = min(width - 1, max(0, int(point[0] * width)))
                step["y"] = min(height - 1, max(0, int(point[1] * height)))
            return {"tool": "sequence", "params": {"steps": [step]}}
        if name in {"click", "move"}:
            return {"tool": name, "params": {
                "x": min(width - 1, max(0, int(point[0] * width))),
                "y": min(height - 1, max(0, int(point[1] * height))),
            }}
        if name == "press_key" and self._keys:
            return {"tool": name, "params": {
                "key": self._keys[min(key_id, len(self._keys) - 1)],
                "hold_ms": min(1000, max(1, int(1 + duration * 999))),
            }}
        if name == "wait":
            return {"tool": name, "params": {"duration_ms": min(1000, max(1, int(1 + duration * 999)))}}
        return None
