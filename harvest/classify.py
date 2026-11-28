#!/usr/bin/env python3
"""Classify harvested samples by game, phase, action family and quality.

Purely a data step: no training, no model. Reads a manifest JSONL and writes
`manifest_labeled.jsonl` plus `class_report.json` with label distributions and
suggested sampling weights.

Usage:
  python3 harvest/classify.py --manifest harvest_out/manifest.jsonl \
      --out harvest_out/manifest_labeled.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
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


def percentile_buckets(values: list[int]) -> tuple[int, int]:
    ordered = sorted(values)
    if not ordered:
        return 0, 0
    return ordered[len(ordered) // 3], ordered[2 * len(ordered) // 3]


def classify(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_game: dict[str, list[int]] = collections.defaultdict(list)
    for i, row in enumerate(rows):
        by_game[str(row.get("game_id"))].append(int(row.get("image_bytes") or 0))
    cuts = {g: percentile_buckets(v) for g, v in by_game.items()}

    out: list[dict[str, Any]] = []
    prev_by_worker: dict[str, dict[str, Any]] = {}
    for row in rows:
        worker = str(row.get("worker"))
        prev = prev_by_worker.get(worker)
        elapsed = float(row.get("elapsed_s") or 0.0)
        prev_elapsed = float(prev.get("elapsed_s") or 0.0) if prev else 0.0
        restarted = prev is not None and elapsed < prev_elapsed - 0.5
        phase = "start" if elapsed < 3.0 else ("restart" if restarted else "play")

        # The sample's own action was accepted iff the NEXT observation reports
        # last_action.ok == True and still belongs to the same game/episode.
        accepted: bool | None = None
        if prev is not None and not restarted and prev.get("game_id") == row.get("game_id"):
            flag = row.get("last_action_ok")
            if isinstance(flag, bool):
                accepted = flag

        size = int(row.get("image_bytes") or 0)
        lo, hi = cuts.get(str(row.get("game_id")), (0, 0))
        novelty = "low_detail" if size <= lo else ("high_detail" if size >= hi else "normal")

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
        rec = dict(row)
        rec["labels"] = labels
        out.append(rec)
        prev_by_worker[worker] = row
    return out


def report(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def counter(field: str) -> dict[str, int]:
        c: collections.Counter[str] = collections.Counter()
        for r in rows:
            labels = r["labels"]
            if field == "accepted":
                value = labels[field]
                key = "unknown" if value is None else str(value)
            else:
                value = labels[field]
                key = json.dumps(value) if isinstance(value, list) else str(value)
            c[key] += 1
        return dict(c.most_common())

    usable = sum(1 for r in rows if r["labels"]["usable"])
    return {
        "total": len(rows),
        "usable": usable,
        "usable_rate": round(usable / len(rows), 4) if rows else 0.0,
        "by_game": counter("game_id"),
        "by_phase": counter("phase"),
        "by_action_family": counter("action_family"),
        "by_tool": counter("tool"),
        "by_accepted": counter("accepted"),
        "by_novelty": counter("novelty"),
        "by_viewport": counter("viewport"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default="harvest_out/manifest.jsonl")
    ap.add_argument("--out", default="harvest_out/manifest_labeled.jsonl")
    ap.add_argument("--report", default="harvest_out/class_report.json")
    args = ap.parse_args()

    src = Path(args.manifest)
    rows = [json.loads(line) for line in src.open(encoding="utf-8") if line.strip()]
    labeled = classify(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for row in labeled:
            fh.write(json.dumps(row) + "\n")
    rep = report(labeled)
    Path(args.report).write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
