"""Collect public runner traces on disk. No model or training dependencies."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

GAMES = ("asteroid_capitalist", "blarglike", "cavebots", "off_line")
SOURCES = ("progress-data-v2-seed1", "progress-data-v2-seed2", "fourgame-expand-v3-c",
           "progress-ab-v2-candidate", "progress-candidate-v1", "progress-ab-v2-baseline",
           "progress-old-checkpoint-v1", "browser-init-v1")


def examples(root, sources, excluded, report):
    for source in sources:
        for episode in sorted((root / source).rglob("episode.json")):
            folder = episode.parent
            game = folder.name
            if game not in GAMES or json.loads(episode.read_text())["status"] != "ok":
                continue
            previous = None
            for line in (folder / "steps.jsonl").read_text().splitlines():
                row = json.loads(line)
                path = folder / "frames" / f"{row['step']:04d}.jpg"
                if hashlib.sha256(path.read_bytes()).hexdigest() != row["obs_image_sha256"]:
                    raise ValueError(f"Unmatched frame {path}")
                with Image.open(path) as frame:
                    w, h = frame.size
                    current = np.asarray(frame.convert("RGB").resize((96, 64)))
                digest = hashlib.sha256(current.tobytes()).hexdigest()
                if digest in excluded:
                    report["excluded_holdout_frames"] += 1
                    previous = None
                    continue
                pair = np.concatenate([current, current if previous is None else previous], axis=2)
                previous = current
                if not row["ok"] or row.get("meta", {}).get("error_class"):
                    continue
                params = row["params"]
                if row["tool"] == "sequence":
                    if len(params["steps"]) != 1:
                        raise ValueError("Expected a one-step sequence")
                    params = params["steps"][0]
                key = params.get("key") or (params.get("keys") or [""])[0]
                target = (row["tool"], key, params.get("x", -w)/w, params.get("y", -h)/h,
                          params.get("hold_ms", params.get("duration_ms", 0)),
                          params.get("button") or (params.get("buttons") or [""])[0])
                yield game, pair, target, digest, source


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    excluded, report = set(), Counter()
    for split, sources in (("holdout", ["progress-holdout-v1"]), ("train", SOURCES)):
        rows, seen = [], set()
        for game, pair, target, digest, source in examples(args.runs, sources, excluded, report):
            identity = (game, hashlib.sha256(pair.tobytes()).digest(), target)
            if split == "train" and identity in seen:
                report["duplicate_training_pairs"] += 1
                continue
            seen.add(identity)
            rows.append((game, pair, target, digest, source))
        counts = Counter(r[0] for r in rows)
        if set(counts) != set(GAMES) or (split == "holdout" and len(rows) != 949):
            raise ValueError(f"Incomplete {split} {counts}")
        if split == "holdout":
            excluded.update(r[3] for r in rows)
        print(split, counts, flush=True)
        np.savez_compressed(args.out / (split + ".npz"), frames=np.stack([r[1] for r in rows]),
                            games=[r[0] for r in rows], actions=[json.dumps(r[2]) for r in rows],
                            hashes=[r[3] for r in rows], sources=[r[4] for r in rows])
    print(report)
    (args.out / "dataset-metadata.json").write_text(json.dumps({
        "id": "bayazidhs/gga-temporal-traces-v1", "title": "GGA Temporal Traces V1",
        "licenses": [{"name": "other"}]}))


if __name__ == "__main__":
    main()
