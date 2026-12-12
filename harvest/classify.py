#!/usr/bin/env python3
"""Classify harvested samples by game, phase, action family and quality.

Purely a data step: no training, no model. Reads a manifest JSONL and writes
`manifest_labeled.jsonl` plus `class_report.json` with label distributions and
suggested sampling weights.

Streaming: reads the manifest twice (once for per-game image-size cutoffs,
once to label and write), so it never holds more than one row in memory.
Safe for multi-million-row manifests on small machines.

Usage:
  python3 harvest/classify.py --manifest harvest_out/combined_manifest.jsonl \
      --out harvest_out/combined_labeled.jsonl --report docs/class_report_final.json
"""
from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path
from typing import Any

POINTER = {"click", "move", "drag", "scroll"}
KEYBOARD = {"press_key", "key_down", "key_up", "hold_keys"}
PLAN = {"sequence"}
IDLE = {"wait", "skip"}


def tool_family(tool: str) -> str:
    if tool in POINTER:
        return "pointer"
    if tool in KEYBOARD:
        return "keyboard"
    if tool in PLAN:
        return "plan"
    if tool in IDLE:
        return "idle"
    return "other"


def _key_int(v: Any) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return 0


def percentile_cuts(values: list[int]) -> tuple[int, int]:
    if not values:
        return 0, 0
    ordered = sorted(values)
    n = len(ordered)
    return ordered[n // 3], ordered[2 * n // 3]


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def pass1_cuts(manifest: Path) -> dict[str, tuple[int, int]]:
    """First pass: collect image_bytes per game_id, return percentile cuts."""
    per_game: dict[str, list[int]] = collections.defaultdict(list)
    for row in iter_jsonl(manifest):
        gid = str(row.get("game_id"))
        size = _key_int(row.get("image_bytes"))
        if size > 0:
            per_game[gid].append(size)
    return {g: percentile_cuts(v) for g, v in per_game.items()}


def classify_row(row: dict[str, Any], cuts: dict[str, tuple[int, int]],
                 prev_by_worker: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Classify one row; update prev_by_worker in place; return labels dict."""
    worker = str(row.get("worker"))
    prev = prev_by_worker.get(worker)
    elapsed = float(row.get("elapsed_s") or 0.0)
    prev_elapsed = float(prev.get("elapsed_s") or 0.0) if prev else 0.0
    restarted = prev is not None and elapsed < prev_elapsed - 0.5
    phase = "start" if elapsed < 3.0 else ("restart" if restarted else "play")

    flag = row.get("last_action_ok")
    accepted: bool | None = None
    if prev is not None and not restarted and prev.get("game_id") == row.get("game_id"):
        if isinstance(flag, bool):
            accepted = flag

    size = _key_int(row.get("image_bytes"))
    lo, hi = cuts.get(str(row.get("game_id")), (0, 0))
    if size <= lo:
        novelty = "low_detail"
    elif size >= hi:
        novelty = "high_detail"
    else:
        novelty = "normal"

    usable = bool(accepted is True and phase != "restart" and size > 1000)
    weight = 1.0 if usable else (0.4 if accepted is False else 0.2)

    labels = {
        "game_id": row.get("game_id"),
        "genre": row.get("genre"),
        "phase": phase,
        "action_family": tool_family(str(row.get("tool"))),
        "tool": row.get("tool"),
        "accepted": accepted,
        "novelty": novelty,
        "viewport": [row.get("width"), row.get("height")],
        "policy": row.get("policy"),
        "usable": usable,
        "sample_weight": weight,
    }
    prev_by_worker[worker] = row
    return labels


def report_counter(counter: collections.Counter[str]) -> dict[str, int]:
    return dict(counter.most_common())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default="harvest_out/combined_manifest.jsonl")
    ap.add_argument("--out", default="harvest_out/combined_labeled.jsonl")
    ap.add_argument("--report", default="docs/class_report_final.json")
    args = ap.parse_args()

    src = Path(args.manifest)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Pass 1: per-game image-size percentile cuts.
    cuts = pass1_cuts(src)

    # Pass 2: label each row, write immediately, accumulate counters.
    counts = collections.Counter()
    total = usable = 0
    by_game: collections.Counter[str] = collections.Counter()
    by_phase: collections.Counter[str] = collections.Counter()
    by_family: collections.Counter[str] = collections.Counter()
    by_tool: collections.Counter[str] = collections.Counter()
    by_accepted: collections.Counter[str] = collections.Counter()
    by_novelty: collections.Counter[str] = collections.Counter()
    by_viewport: collections.Counter[str] = collections.Counter()
    prev_by_worker: dict[str, dict[str, Any]] = {}

    with out_path.open("w", encoding="utf-8") as target:
        for row in iter_jsonl(src):
            total += 1
            labels = classify_row(row, cuts, prev_by_worker)
            if labels["usable"]:
                usable += 1
            counts["total"] += 1

            by_game[str(labels["game_id"])] += 1
            by_phase[labels["phase"]] += 1
            by_family[labels["action_family"]] += 1
            by_tool[str(labels["tool"])] += 1
            key = "unknown" if labels["accepted"] is None else str(labels["accepted"])
            by_accepted[key] += 1
            by_novelty[labels["novelty"]] += 1
            vp = labels["viewport"]
            by_viewport[json.dumps(vp)] += 1

            rec = dict(row)
            rec["labels"] = labels
            target.write(json.dumps(rec) + "\n")

    report = {
        "total": total,
        "usable": usable,
        "usable_rate": round(usable / total, 4) if total else 0.0,
        "by_game": report_counter(by_game),
        "by_phase": report_counter(by_phase),
        "by_action_family": report_counter(by_family),
        "by_tool": report_counter(by_tool),
        "by_accepted": report_counter(by_accepted),
        "by_novelty": report_counter(by_novelty),
        "by_viewport": report_counter(by_viewport),
    }
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
