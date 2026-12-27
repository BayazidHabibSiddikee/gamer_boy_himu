#!/usr/bin/env python3
"""Package successful local GGA evaluation traces as action-model shards.

Requires a runner output created with ``gga.runner --frames``. Every image is
matched to its own step by SHA-256 before inclusion. This is policy
self-distillation from local public-game runs, not human labeling of hidden or
evaluation data.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image


def sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def scale_params(value: Any, sx: float, sy: float) -> Any:
    if isinstance(value, dict):
        result = {}
        for key, child in value.items():
            if key in ("x", "x2") and isinstance(child, (int, float)):
                result[key] = round(child * sx)
            elif key in ("y", "y2") and isinstance(child, (int, float)):
                result[key] = round(child * sy)
            else:
                result[key] = scale_params(child, sx, sy)
        return result
    if isinstance(value, list):
        return [scale_params(child, sx, sy) for child in value]
    return value


class ShardWriter:
    def __init__(self, out: Path, limit: int) -> None:
        self.out = out
        self.limit = limit
        self.count = 0
        self.index = -1
        self.tar: tarfile.TarFile | None = None
        self.manifest = (out / "manifest.jsonl").open("x", encoding="utf-8")

    def add(self, image: bytes, meta: dict[str, Any]) -> None:
        if self.tar is None or self.count % self.limit == 0:
            if self.tar is not None:
                self.tar.close()
            self.index += 1
            self.shard = self.out / f"expert_{self.index:05d}.tar"
            self.tar = tarfile.open(self.shard, "w")
        assert self.tar is not None
        row = {"shard": str(self.shard), **meta}
        for suffix, content in ((".jpg", image),
                                (".json", json.dumps(meta).encode("utf-8"))):
            info = tarfile.TarInfo(meta["key"] + suffix)
            info.size = len(content)
            self.tar.addfile(info, io.BytesIO(content))
        self.manifest.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.count += 1

    def close(self) -> None:
        if self.tar is not None:
            self.tar.close()
        self.manifest.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True,
                        help="runner output root containing per-game episode.json and frames/")
    parser.add_argument("--games-json", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True,
                        help="new output directory")
    parser.add_argument("--image-size", type=int, default=320)
    parser.add_argument("--quality", type=int, default=50)
    parser.add_argument("--shard-size", type=int, default=1000)
    parser.add_argument("--policy-version", default="progress_eval_v1")
    args = parser.parse_args()
    if min(args.image_size, args.shard_size) <= 0:
        parser.error("image size and shard size must be positive")
    if not args.run.is_dir() or not args.games_json.is_file():
        parser.error("run directory and games.json must exist")
    games = json.loads(args.games_json.read_text(encoding="utf-8"))["games"]
    episodes = sorted(args.run.glob("*/episode.json"))
    if not episodes:
        parser.error("no per-game episode.json files found under --run")
    args.out.mkdir(parents=True, exist_ok=False)

    writer = ShardWriter(args.out, args.shard_size)
    reports = []
    action_counts: dict[str, Counter[str]] = defaultdict(Counter)
    source_hashes: dict[str, str] = {}
    try:
        for episode_path in episodes:
            episode = json.loads(episode_path.read_text(encoding="utf-8"))
            game_id = str(episode.get("game") or episode_path.parent.name)
            if episode.get("status") != "ok":
                reports.append({"game_id": game_id, "status": episode.get("status"),
                                "included": 0, "skipped": "episode was not clean"})
                continue
            game = games.get(game_id)
            if game is None:
                reports.append({"game_id": game_id, "status": "unknown_game",
                                "included": 0, "skipped": "not in public games.json"})
                continue
            steps_path = episode_path.parent / "steps.jsonl"
            frames_dir = episode_path.parent / "frames"
            if not steps_path.is_file() or not frames_dir.is_dir():
                reports.append({"game_id": game_id, "status": "missing_frames",
                                "included": 0, "skipped": "run without --frames"})
                continue

            included = hash_mismatches = missing_frames = invalid_actions = 0
            step_hash = sha256(steps_path.read_bytes())
            source_hashes[str(steps_path)] = step_hash
            with steps_path.open(encoding="utf-8") as stream:
                for line_no, line in enumerate(stream, 1):
                    try:
                        step = json.loads(line)
                    except json.JSONDecodeError:
                        invalid_actions += 1
                        continue
                    step_number = int(step.get("step", line_no))
                    frame_path = frames_dir / f"{step_number:04d}.jpg"
                    if not frame_path.is_file():
                        missing_frames += 1
                        continue
                    image_bytes = frame_path.read_bytes()
                    expected_hash = step.get("obs_image_sha256")
                    if expected_hash and sha256(image_bytes) != expected_hash:
                        hash_mismatches += 1
                        continue
                    if not step.get("ok", False):
                        invalid_actions += 1
                        continue
                    try:
                        params = copy.deepcopy(step.get("params") or {})
                        with Image.open(io.BytesIO(image_bytes)) as image:
                            source_width, source_height = image.size
                            image = image.convert("RGB")
                            image.thumbnail((args.image_size, args.image_size),
                                            Image.Resampling.LANCZOS)
                            width, height = image.size
                            buffer = io.BytesIO()
                            image.save(buffer, "JPEG", quality=args.quality)
                            encoded_image = buffer.getvalue()
                        scaled = scale_params(
                            params, width / source_width, height / source_height
                        )
                    except Exception:
                        invalid_actions += 1
                        continue

                    action_counts[game_id][str(step.get("tool") or "skip")] += 1
                    key = f"eval_{game_id}_{step_number:09d}"
                    meta = {
                        "key": key,
                        "worker": "evaluation_trace",
                        "game_id": game_id,
                        "title": game["title"],
                        "genre": game["genre"],
                        "elapsed_s": step.get("elapsed_s"),
                        "frame": step.get("frame"),
                        "description": game.get("description", ""),
                        "controls": game.get("controls", ""),
                        "width": width,
                        "height": height,
                        "held": {},
                        "program_left_s": None,
                        "last_action_ok": True,
                        "policy": "progress_eval_trace",
                        "policy_version": args.policy_version,
                        "game_seed": None,
                        "tool": step.get("tool") or "skip",
                        "params": scaled,
                        "original_params": params,
                        "source_step": step_number,
                        "source_image_sha256": sha256(image_bytes),
                        "source_steps_sha256": step_hash,
                        "image_bytes": len(encoded_image),
                        "img_size": max(width, height),
                    }
                    writer.add(encoded_image, meta)
                    included += 1
            reports.append({
                "game_id": game_id,
                "status": episode.get("status"),
                "episode_steps": episode.get("steps"),
                "visible_score": episode.get("score"),
                "included": included,
                "missing_frames": missing_frames,
                "hash_mismatches": hash_mismatches,
                "invalid_actions": invalid_actions,
                "episode_sha256": sha256(episode_path.read_bytes()),
            })
    finally:
        writer.close()

    summary = {
        "source_run": str(args.run.resolve()),
        "source_run_sha256": sha256((args.run / "run.json").read_bytes())
        if (args.run / "run.json").is_file() else None,
        "image_size": args.image_size,
        "policy_version": args.policy_version,
        "episodes": reports,
        "included_total": writer.count,
        "action_counts_by_game": {
            game_id: dict(counts) for game_id, counts in action_counts.items()
        },
        "source_hashes": source_hashes,
        "note": "Local public-game policy traces; labels are actual harness replies.",
    }
    (args.out / "source_audit.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"included_total": writer.count,
                      "action_counts_by_game": summary["action_counts_by_game"],
                      "episodes": reports,
                      "output": str(args.out)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
