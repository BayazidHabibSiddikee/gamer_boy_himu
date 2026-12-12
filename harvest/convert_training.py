#!/usr/bin/env python3
"""Convert classified manifest to training dataset.

Purely a data step: no training, no model. Reads the combined labeled
manifest, keeps only `usable` samples, rescales action coordinates from
the original viewport to the stored 320px image space, and writes
train/val JSONL splits stratified by game.

Output record:
{
  "image_key": "...",              # tar member key for <key>.jpg
  "image_file": "...",             # <key>.jpg filename
  "shard": "...",                  # tar file path (relative or absolute)
  "text_input": "...",             # prompt: game, brief, controls, state
  "action": {"tool": "...", "params": {...}},   # params rescaled to img_size
  "img_size": 320,
  "metadata": {
    "game_id": ..., "title": ..., "genre": ...,
    "phase": ..., "sample_weight": ..., "accepted": ...,
    "viewport": [w, h],            # original viewport
    "elapsed_s": ..., "frame": ...
  }
}

Usage:
  python3 harvest/convert_training.py \
      --manifest harvest_out/combined_labeled.jsonl \
      --out-dir harvest_out/training \
      --img-size 320 --val-fraction 0.1 --seed 42
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


def scale_coord(val: Any, from_size: int, to_size: int) -> Any:
    if val is None or from_size <= 0:
        return val
    return round(float(val) * to_size / from_size)


def rescale_params(params: dict[str, Any], width: int, height: int,
                   img_size: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    sx = img_size / width if width else 1.0
    sy = img_size / height if height else 1.0
    for key, val in params.items():
        if key in ("x", "x2") and isinstance(val, (int, float)):
            out[key] = scale_coord(val, width, img_size)
        elif key in ("y", "y2") and isinstance(val, (int, float)):
            out[key] = scale_coord(val, height, img_size)
        else:
            out[key] = val
    return out


def format_text_input(row: dict[str, Any], labels: dict[str, Any]) -> str:
    parts: list[str] = []
    parts.append(f"game: {row.get('title') or ''} ({row.get('genre') or ''})")
    desc = (row.get("description") or "").strip()
    if desc:
        parts.append(f"brief: {desc}")
    controls = (row.get("controls") or "").strip()
    if controls:
        parts.append(f"controls: {controls}")
    parts.append(f"viewport: {row.get('width')}x{row.get('height')}")
    parts.append(f"elapsed_s: {row.get('elapsed_s')}")
    parts.append(f"frame: {row.get('frame')}")
    held = row.get("held") or {}
    keys = held.get("keys") or []
    buttons = held.get("buttons") or []
    pointer = held.get("pointer")
    parts.append(f"held_keys: {','.join(keys) if keys else 'none'}")
    parts.append(f"held_buttons: {','.join(buttons) if buttons else 'none'}")
    parts.append(f"pointer: {pointer[0]},{pointer[1]}" if pointer else "pointer: none")
    parts.append(f"program_left_s: {row.get('program_left_s')}")
    parts.append("action:")
    return "\n".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default="harvest_out/combined_labeled.jsonl")
    ap.add_argument("--out-dir", default="harvest_out/training")
    ap.add_argument("--img-size", type=int, default=320)
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-per-game", type=int, default=0,
                    help="debug cap per game; 0 = unlimited")
    args = ap.parse_args()

    src = Path(args.manifest)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    per_game: dict[str, list[dict[str, Any]]] = defaultdict(list)

    kept = total = 0
    with src.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            total += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            labels = row.get("labels") or {}
            if not labels.get("usable"):
                continue
            gid = str(labels.get("game_id"))
            if args.max_per_game and len(per_game[gid]) >= args.max_per_game:
                continue
            kept += 1

            width = row.get("width")
            height = row.get("height")
            action_params = rescale_params(
                dict(row.get("params") or {}), width, height, args.img_size
            )

            rec = {
                "image_key": row.get("key"),
                "image_file": f"{row.get('key')}.jpg",
                "shard": row.get("shard"),
                "text_input": format_text_input(row, labels),
                "action": {"tool": row.get("tool"), "params": action_params},
                "img_size": args.img_size,
                "metadata": {
                    "game_id": gid,
                    "title": row.get("title"),
                    "genre": labels.get("genre"),
                    "phase": labels.get("phase"),
                    "sample_weight": labels.get("sample_weight"),
                    "accepted": labels.get("accepted"),
                    "novelty": labels.get("novelty"),
                    "viewport": [width, height],
                    "elapsed_s": row.get("elapsed_s"),
                    "frame": row.get("frame"),
                    "policy": labels.get("policy"),
                },
            }
            per_game[gid].append(rec)

    # Stratified split by game.
    train_records: list[dict[str, Any]] = []
    val_records: list[dict[str, Any]] = []
    for gid, recs in per_game.items():
        rng.shuffle(recs)
        n_val = max(1, int(len(recs) * args.val_fraction))
        val_records.extend(recs[:n_val])
        train_records.extend(recs[n_val:])

    rng.shuffle(train_records)
    rng.shuffle(val_records)

    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val.jsonl"
    with train_path.open("w", encoding="utf-8") as fh:
        for rec in train_records:
            fh.write(json.dumps(rec) + "\n")
    with val_path.open("w", encoding="utf-8") as fh:
        for rec in val_records:
            fh.write(json.dumps(rec) + "\n")

    summary = {
        "total_input": total,
        "kept_usable": kept,
        "train": len(train_records),
        "val": len(val_records),
        "img_size": args.img_size,
        "by_game": {g: len(r) for g, r in per_game.items()},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
