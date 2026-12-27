#!/usr/bin/env python3
"""Convert an accepted local Shofo sample into audited GGA-style frame shards.

The output is intended for image-only representation pretraining. The external
controls are retained verbatim in metadata and are deliberately not mapped to
GGA tool labels: the recording's mouse semantics and objectives are game
specific. Input layout follows the Shofo dataset card:
  <session>/video.mkv, frames.csv, session.json

This script does not download gated files or accept dataset conditions.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import tarfile
from pathlib import Path
from typing import Any

import cv2
from PIL import Image


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_id(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_-]+", "_", value).strip("_")
    return value[:80] or "session"


class ShardWriter:
    def __init__(self, out_dir: Path, shard_size: int, img_size: int,
                 quality: int) -> None:
        self.out_dir = out_dir
        self.shard_size = shard_size
        self.img_size = img_size
        self.quality = quality
        self.count = 0
        self.shard_index = -1
        self.archive: tarfile.TarFile | None = None
        self.manifest = (out_dir / "manifest.jsonl").open("x", encoding="utf-8")

    def _rotate(self) -> None:
        if self.archive is not None:
            self.archive.close()
        self.shard_index += 1
        path = self.out_dir / f"external_{self.shard_index:05d}.tar"
        self.archive = tarfile.open(path, "w")
        self.shard_path = path

    def add(self, session_id: str, frame_id: int, frame_bgr: Any,
            row: dict[str, str], session: dict[str, Any], timestamp_ms: float) -> None:
        if self.archive is None or self.count % self.shard_size == 0:
            self._rotate()
        assert self.archive is not None
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(frame_rgb)
        width, height = image.size
        image.thumbnail((self.img_size, self.img_size), Image.Resampling.LANCZOS)
        image_buf = io.BytesIO()
        image.save(image_buf, "JPEG", quality=self.quality, optimize=False)

        key = f"{session_id}_{frame_id:09d}"
        raw_input = {
            name: row.get(name, "")
            for name in ("input_keys", "input_actions", "input_mouse_buttons",
                         "cursor_x", "cursor_y", "input_mouse_dx", "input_mouse_dy",
                         "scroll", "input_events")
        }
        metadata = {
            "key": key,
            "worker": "external",
            "game_id": "unknown",
            "title": session.get("game_title") or session.get("game") or "external gameplay",
            "genre": None,
            "elapsed_s": timestamp_ms / 1000.0,
            "frame": frame_id,
            "description": "External gameplay recording; no GGA objective provided.",
            "controls": "See source session keybindings; raw controls kept in external_input.",
            "width": width,
            "height": height,
            "held": {},
            "program_left_s": None,
            "last_action_ok": None,
            "policy": "external_shofo_image_pretrain",
            "policy_version": "v1",
            "game_seed": None,
            "tool": "skip",
            "params": {},
            "external_input": raw_input,
            "source_game": session.get("game_title") or session.get("game") or "unknown",
            "source_session": session_id,
            "source_timestamp_ms": timestamp_ms,
            "source_keybindings": session.get("keybindings", {}),
            "image_bytes": len(image_buf.getvalue()),
            "img_size": max(image.size),
        }
        for suffix, payload in ((f"{key}.jpg", image_buf.getvalue()),
                                (f"{key}.json", json.dumps(metadata).encode("utf-8"))):
            info = tarfile.TarInfo(suffix)
            info.size = len(payload)
            self.archive.addfile(info, io.BytesIO(payload))
        manifest_row = {"shard": str(self.shard_path), **metadata}
        self.manifest.write(json.dumps(manifest_row, ensure_ascii=False) + "\n")
        self.count += 1

    def close(self) -> None:
        if self.archive is not None:
            self.archive.close()
        self.manifest.close()


def convert_session(session_dir: Path, writer: ShardWriter,
                    interval_ms: int, max_samples: int = 0) -> dict[str, Any]:
    video_path = session_dir / "video.mkv"
    csv_path = session_dir / "frames.csv"
    session_path = session_dir / "session.json"
    if not (video_path.is_file() and csv_path.is_file() and session_path.is_file()):
        raise ValueError(f"expected video.mkv, frames.csv, session.json in {session_dir}")
    session = json.loads(session_path.read_text(encoding="utf-8"))
    session_id = safe_id(str(session.get("session_id") or session_dir.name))
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"could not open video: {video_path}")

    rows = sampled = 0
    prev_timestamp = -1.0
    next_tick = 0.0
    errors: list[str] = []
    try:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            required = {"frame_id", "timestamp_ms"}
            if not reader.fieldnames or not required.issubset(reader.fieldnames):
                raise ValueError(f"{csv_path} missing required columns {sorted(required)}")
            for ordinal, row in enumerate(reader):
                ok, frame = capture.read()
                if not ok:
                    errors.append(f"video ended before CSV row {ordinal}")
                    break
                rows += 1
                try:
                    frame_id = int(row["frame_id"])
                    timestamp_ms = float(row["timestamp_ms"])
                except (TypeError, ValueError):
                    errors.append(f"invalid frame_id/timestamp at CSV row {ordinal}")
                    continue
                if frame_id != ordinal:
                    errors.append(f"frame id {frame_id} does not match row {ordinal}")
                if timestamp_ms < prev_timestamp:
                    errors.append(f"non-monotonic timestamp at frame {frame_id}")
                    continue
                prev_timestamp = timestamp_ms
                if timestamp_ms + 1e-6 < next_tick:
                    continue
                writer.add(session_id, frame_id, frame, row, session, timestamp_ms)
                sampled += 1
                while next_tick <= timestamp_ms + 1e-6:
                    next_tick += interval_ms
                if max_samples and sampled >= max_samples:
                    break
    finally:
        capture.release()
    return {
        "session_id": session_id,
        "game_title": session.get("game_title") or session.get("game") or "unknown",
        "csv_rows_decoded": rows,
        "samples_written": sampled,
        "csv_sha256": sha256(csv_path),
        "video_sha256": sha256(video_path),
        "session_sha256": sha256(session_path),
        "issues": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="root containing session folders with video.mkv, frames.csv, session.json")
    parser.add_argument("--out", type=Path, required=True,
                        help="new output directory; it must not already exist")
    parser.add_argument("--interval-ms", type=int, default=200)
    parser.add_argument("--image-size", type=int, default=320)
    parser.add_argument("--quality", type=int, default=50)
    parser.add_argument("--shard-size", type=int, default=1000)
    parser.add_argument("--max-sessions", type=int, default=0)
    parser.add_argument("--max-samples-per-session", type=int, default=0)
    args = parser.parse_args()
    if min(args.interval_ms, args.image_size, args.shard_size) <= 0:
        parser.error("interval, image size, and shard size must be positive")
    if not args.source.is_dir():
        parser.error(f"source directory not found: {args.source}")
    args.out.mkdir(parents=True, exist_ok=False)
    sessions = sorted(path.parent for path in args.source.rglob("frames.csv"))
    if args.max_sessions:
        sessions = sessions[:args.max_sessions]
    if not sessions:
        parser.error("no session folders containing frames.csv found")

    writer = ShardWriter(args.out, args.shard_size, args.image_size, args.quality)
    reports = []
    try:
        for session_dir in sessions:
            report = convert_session(session_dir, writer, args.interval_ms,
                                     args.max_samples_per_session)
            reports.append(report)
            print(json.dumps(report, ensure_ascii=False), flush=True)
    finally:
        writer.close()
    summary = {
        "source": str(args.source.resolve()),
        "interval_ms": args.interval_ms,
        "image_size": args.image_size,
        "sessions": reports,
        "total_samples": sum(item["samples_written"] for item in reports),
        "source_issues": sum(len(item["issues"]) for item in reports),
        "note": "Image-only pretraining source; external_input is not a GGA action label.",
    }
    (args.out / "source_audit.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"total_samples": summary["total_samples"],
                      "source_issues": summary["source_issues"],
                      "output": str(args.out)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
