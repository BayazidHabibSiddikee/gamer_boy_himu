"""Kaggle CPU collection cell. Save compact public examples and gameplay diagnostics."""
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from pack_temporal import examples, GAMES

os.environ.pop("GGA_PLANNER_URL", None)
os.environ.pop("GGA_FAST_POLICY_PATH", None)
env = dict(os.environ, GGA_HEADLESS="1", PYTHONPATH=str(harness) + os.pathsep +
           os.environ.get("PYTHONPATH", ""))
env.pop("GGA_SEED", None)
out = Path("/kaggle/working")
report = {}
for salt in ("fresh-a", "fresh-b"):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        folder = root / salt
        cmd = [sys.executable, "-m", "gga.runner", "--games", "public",
               "--minutes", "0.65", "--agent", str(out / "agent.py"),
               "--frames", "--out", str(folder), "--salt", salt]
        run = subprocess.run(cmd, cwd=harness, env=env, timeout=1200)
        if run.returncode:
            for path in folder.rglob("*.log"):
                print(path.name, path.read_text(errors="replace")[-1200:], flush=True)
            run.check_returncode()
        for game in GAMES:
            source = folder / game
            episode = json.loads((source / "episode.json").read_text())
            if episode["status"] != "ok" or any(episode.get(k) for k in
                    ("agent_errors", "decision_timeouts", "action_errors", "harness_skips")):
                raise RuntimeError(f"Bad episode {game}: {episode}")
            shutil.copyfile(source / "final.jpg", out / f"{salt}-{game}.jpg")
            steps = [json.loads(line) for line in (source / "steps.jsonl").read_text().splitlines()]
            counts = Counter(r["obs_image_sha256"] for r in steps)
            summary = dict(steps=len(steps), unique=len(counts), most_repeated=max(counts.values()),
                           actions=dict(Counter(r["params"].get("key", r["tool"]) for r in steps)))
            print(salt, game, summary, flush=True)
            report[salt + "/" + game] = summary
        rows = list(examples(root, [salt], set(), Counter()))
        np.savez_compressed(out / (salt + ".npz"), frames=np.stack([r[1] for r in rows]),
                            games=[r[0] for r in rows], actions=[json.dumps(r[2]) for r in rows],
                            hashes=[r[3] for r in rows], sources=[r[4] for r in rows])
        (out / "rollouts.json").write_text(json.dumps(report, indent=2))
