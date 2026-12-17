"""Trajectory harvesting agent for the GGA harness.

Loaded by `python -m gga.game --agent <this file>`. Every decision writes one
WebDataset-style sample (downscaled JPEG + JSON meta) into a tar shard and a
JSONL manifest line. Configuration is entirely through GGA_HARVEST_* env vars.

This is a data-collection tool, NOT a competition agent.
"""
from __future__ import annotations

import atexit
import io
import json
import os
import random
import tarfile
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageStat

from gga.protocol import Action, Observation, ToolSpec

from policy import make_action  # sibling module; gga.game adds this folder to sys.path


OUT = Path(os.environ.get("GGA_HARVEST_OUT", "harvest_out"))
WORKER = os.environ.get("GGA_HARVEST_WORKER", "w0")
POLICY = os.environ.get("GGA_HARVEST_POLICY", "random")
SEED = int(os.environ.get("GGA_HARVEST_SEED", "0"))
MAX_SAMPLES = int(os.environ.get("GGA_HARVEST_MAX_SAMPLES", "1000000"))
SHARD_SIZE = int(os.environ.get("GGA_HARVEST_SHARD_SIZE", "1000"))
IMG_SIZE = int(os.environ.get("GGA_HARVEST_IMG_SIZE", "320"))
QUALITY = int(os.environ.get("GGA_HARVEST_QUALITY", "45"))
DIFF_THRESHOLD = float(os.environ.get("GGA_HARVEST_DIFF", "3"))
FORCE_EVERY = max(1, int(os.environ.get("GGA_HARVEST_FORCE_EVERY", "5")))


def _count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("rb") as fh:
        return sum(1 for _ in fh)


class Agent:
    def __init__(self) -> None:
        OUT.mkdir(parents=True, exist_ok=True)
        self.rng = random.Random(SEED)
        self.manifest = OUT / f"manifest_{WORKER}.jsonl"
        # Resume support: existing manifest lines are already-written samples,
        # so continue counting from there and never overwrite an existing shard.
        existing = _count_lines(self.manifest)
        self.count = existing
        self.step_no = 0
        self.done = False
        self.prev_thumb: bytes | None = None
        self._shard: tarfile.TarFile | None = None
        self._shard_path: Path | None = None
        self._manifest_fh = self.manifest.open("a", encoding="utf-8")
        atexit.register(self.close)
        self._open_shard()

    def _open_shard(self) -> None:
        if self._shard is not None:
            self._shard.close()
        self._shard_path = OUT / f"{WORKER}_{self.count // SHARD_SIZE:06d}.tar"
        self._shard = tarfile.open(self._shard_path, "w")

    def close(self) -> None:
        if self._shard is not None:
            self._shard.close()
            self._shard = None
        if not self._manifest_fh.closed:
            self._manifest_fh.close()

    def _encode(self, jpeg: bytes) -> tuple[bytes, bytes]:
        with Image.open(io.BytesIO(jpeg)) as img:
            img.draft("RGB", (IMG_SIZE, IMG_SIZE))  # faster JPEG decode at smaller scale
            thumb = img.convert("L").resize((32, 32))
            thumb_bytes = thumb.tobytes()
            small = img.copy()
            small.thumbnail((IMG_SIZE, IMG_SIZE))
            buf = io.BytesIO()
            small.convert("RGB").save(buf, format="JPEG", quality=QUALITY)
            return buf.getvalue(), thumb_bytes

    def _worth_keeping(self, thumb: bytes) -> bool:
        if self.prev_thumb is None:
            return True
        if self.step_no % FORCE_EVERY == 0:
            return True
        prev = Image.frombytes("L", (32, 32), self.prev_thumb)
        cur = Image.frombytes("L", (32, 32), thumb)
        diff = ImageStat.Stat(ImageChops.difference(prev, cur)).mean[0]
        return diff >= DIFF_THRESHOLD

    def _write(self, key: str, image: bytes, meta: dict[str, Any]) -> None:
        assert self._shard is not None
        for suffix, payload in ((f"{key}.jpg", image),
                                (f"{key}.json", json.dumps(meta).encode("utf-8"))):
            info = tarfile.TarInfo(suffix)
            info.size = len(payload)
            info.mtime = int(time.time())
            self._shard.addfile(info, io.BytesIO(payload))
        self._manifest_fh.write(json.dumps({"shard": str(self._shard_path),
                                            "key": key, **meta}) + "\n")
        self._manifest_fh.flush()

    def step(self, obs: Observation, tools: list[ToolSpec]) -> Action:
        self.step_no += 1
        info: dict[str, Any] = obs.info or {}
        width = int(info.get("width") or 640)
        height = int(info.get("height") or 640)
        controls = str(info.get("controls", ""))

        action = make_action(
            tools, width, height, self.rng, POLICY, controls,
            image=obs.image, elapsed_s=float(obs.elapsed_s or 0.0),
            game_id=info.get("game_id"),
        )

        if not self.done:
            image, thumb = self._encode(obs.image)
            keep = self._worth_keeping(thumb)
            self.prev_thumb = thumb
            if keep:
                key = f"{WORKER}_{self.count:09d}"
                meta = {
                    "key": key,
                    "worker": WORKER,
                    "game_id": info.get("game_id"),
                    "title": info.get("title"),
                    "genre": info.get("genre"),
                    "elapsed_s": obs.elapsed_s,
                    "frame": obs.frame,
                    "description": info.get("description", ""),
                    "controls": controls,
                    "width": width,
                    "height": height,
                    "held": obs.held,
                    "program_left_s": obs.program_left_s,
                    "last_action_ok": (obs.last_action or {}).get("ok"),
                    "policy": POLICY,
                    "tool": action.tool,
                    "params": action.params,
                    "image_bytes": len(image),
                    "img_size": IMG_SIZE,
                    "ts": time.time(),
                }
                self._write(key, image, meta)
                self.count += 1
                if self.count % SHARD_SIZE == 0:
                    self._open_shard()
                if self.count >= MAX_SAMPLES:
                    self.done = True
                    self.close()
        return action
