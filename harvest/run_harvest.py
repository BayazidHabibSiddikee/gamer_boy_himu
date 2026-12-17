#!/usr/bin/env python3
"""Parallel trajectory harvester for the 4 public GGA games.

Runs the real gga.game harness with harvest_agent.py as the agent, sharding
downscaled frames + action metadata into WebDataset-style tar files.

Example pilot (1 minute, 1 worker, ~2k samples):
  python harvest/run_harvest.py --harness /path/to/CupCake_VM/competition/gga/data \
      --python /path/to/CupCake_VM/competition/gga/.venv/bin/python \
      --out harvest_out --target-frames 2000 --minutes 1 --workers 1

Full-scale target (4M frames, 4 workers, 10-minute episodes):
  ... --target-frames 4000000 --minutes 10 --workers 4
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
AGENT = HERE / "harvest_agent.py"


def _count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("rb") as fh:
        return sum(1 for _ in fh)


def worker(wid: int, cfg: dict) -> None:
    out = Path(cfg["out"])
    manifest = out / f"manifest_w{wid}.jsonl"
    per_worker = math.ceil(cfg["target"] / cfg["workers"])
    env = os.environ.copy()
    env.update({
        "GGA_HEADLESS": "1",
        "GGA_HARVEST_OUT": str(out),
        "GGA_HARVEST_WORKER": f"w{wid}",
        "GGA_HARVEST_POLICY": cfg["policy"],
        "GGA_HARVEST_SEED": str(cfg["seed"] + wid),
        "GGA_HARVEST_MAX_SAMPLES": str(per_worker),
        "GGA_HARVEST_IMG_SIZE": str(cfg["img_size"]),
        "GGA_HARVEST_QUALITY": str(cfg["quality"]),
        "GGA_HARVEST_DIFF": str(cfg["diff"]),
        "GGA_HARVEST_FORCE_EVERY": str(cfg["force_every"]),
        "GGA_HARVEST_SHARD_SIZE": str(cfg["shard_size"]),
        "PLAYWRIGHT_BROWSERS_PATH": str(Path(cfg["harness"]) / "kit" / "browsers"),
    })

    games = cfg["games"]
    episode = 0
    failures = 0
    started_at = time.time()
    while _count_lines(manifest) < per_worker:
        if cfg["hours"] and time.time() - started_at >= cfg["hours"] * 3600:
            print(f"[w{wid}] time cap ({cfg['hours']} h) reached; stopping", flush=True)
            break
        game = games[(wid + episode) % len(games)]
        episode += 1
        cmd = [cfg["python"], "-m", "gga.game", "--game", game,
               "--agent", str(AGENT), "--minutes", str(cfg["minutes"])]
        started = time.time()
        try:
            proc = subprocess.run(cmd, cwd=cfg["harness"], env=env,
                                  capture_output=True, text=True,
                                  timeout=cfg["minutes"] * 60 + 300)
            result = None
            for line in proc.stdout.splitlines():
                if line.startswith("{"):
                    result = json.loads(line)
            status = (result or {}).get("status", "?")
            n = _count_lines(manifest)
            print(f"[w{wid}] ep={episode} game={game} status={status} "
                  f"steps={(result or {}).get('steps')} samples={n} "
                  f"elapsed={time.time()-started:.0f}s", flush=True)
            # gga.game exits 1 for action_error too; with an exploratory policy
            # a few refusals per episode are expected and must not stop harvesting.
            if status == "action_error":
                failures = 0
            elif result is None or proc.returncode != 0:
                failures += 1
            else:
                failures = 0
            if proc.returncode != 0 and cfg["verbose"] and status != "action_error":
                print(proc.stderr[-1500:], flush=True)
        except subprocess.TimeoutExpired:
            failures += 1
            print(f"[w{wid}] TIMEOUT on {game}", flush=True)
        except Exception as exc:  # noqa: BLE001 - keep harvesting on any episode error
            failures += 1
            print(f"[w{wid}] error: {exc}", flush=True)
        if failures >= 5:
            print(f"[w{wid}] 5 consecutive episode failures; aborting worker", flush=True)
            break
        if cfg["max_episodes"] and episode >= cfg["max_episodes"]:
            break


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--harness", default="data", help="directory containing gga/ and games.json")
    ap.add_argument("--python", default=None, help="python interpreter with playwright installed")
    ap.add_argument("--out", default="harvest_out")
    ap.add_argument("--target-frames", type=int, default=100000)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--games", default=None, help="comma-separated game ids; default: all public")
    ap.add_argument("--policy", choices=["random", "heuristic", "vision"], default="random")
    ap.add_argument("--img-size", type=int, default=320)
    ap.add_argument("--quality", type=int, default=45)
    ap.add_argument("--diff", type=float, default=3.0)
    ap.add_argument("--force-every", type=int, default=5)
    ap.add_argument("--shard-size", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-episodes", type=int, default=0, help="debug cap per worker; 0 = unlimited")
    ap.add_argument("--hours", type=float, default=0, help="stop each worker after this many hours; 0 = no cap")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    harness = Path(args.harness).resolve()
    games_file = harness / "games.json"
    if not games_file.exists():
        raise SystemExit(f"no games.json in {harness}; download the competition dataset first")
    all_games = list(json.loads(games_file.read_text())["games"])
    games = [g.strip() for g in args.games.split(",")] if args.games else all_games
    unknown = set(games) - set(all_games)
    if unknown:
        raise SystemExit(f"unknown game ids: {sorted(unknown)}; available: {all_games}")

    python = args.python
    if python is None:
        candidate = HERE.parent / ".venv" / "bin" / "python"
        python = str(candidate) if candidate.exists() else sys.executable

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cfg = {
        "harness": str(harness), "python": str(Path(python).absolute()), "out": str(out),
        "target": args.target_frames, "workers": args.workers, "minutes": args.minutes,
        "games": games, "policy": args.policy, "img_size": args.img_size,
        "quality": args.quality, "diff": args.diff, "force_every": args.force_every,
        "shard_size": args.shard_size, "seed": args.seed,
        "max_episodes": args.max_episodes, "hours": args.hours, "verbose": args.verbose,
    }
    print(f"Harvesting {args.target_frames} frames from {games} with {args.workers} workers "
          f"-> {out}", flush=True)

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(worker, wid, cfg) for wid in range(args.workers)]
        for future in futures:
            future.result()

    merged = out / "manifest.jsonl"
    with merged.open("w", encoding="utf-8") as target:
        for wid in range(args.workers):
            src = out / f"manifest_w{wid}.jsonl"
            if src.exists():
                with src.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        target.write(line)
    total = _count_lines(merged)
    size = sum(f.stat().st_size for f in out.glob("*.tar")) / 2**30
    print(f"DONE: {total} samples, {size:.2f} GiB of tar shards -> {merged}", flush=True)


if __name__ == "__main__":
    main()
