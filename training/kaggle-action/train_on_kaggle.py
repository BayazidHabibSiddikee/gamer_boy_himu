"""Train and compare a GGA action model using private Kaggle inputs."""

import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import torch

working = Path("/kaggle/working")
input_root = Path("/kaggle/input")
bundle = next((path.parent for path in input_root.rglob("baseline.pt")
               if path.parent.name == "gga-action-training-inputs-v1"), None)
if bundle is None:
    raise SystemExit("Attach the private GGA Action Training Inputs V1 dataset.")
scratch = Path(tempfile.mkdtemp(prefix="gga-shards-"))

def shard(path):
    if path.is_file():
        return path
    target = scratch / (path.name + ".tar")
    entries = sorted(item for item in path.rglob("*") if item.is_file())
    if not entries:
        raise SystemExit(f"The Kaggle input shard is empty or missing: {path.name}")
    with tarfile.open(target, "w") as archive:
        for entry in entries:
            archive.add(entry, arcname=entry.relative_to(path))
    return target

training = [shard(path) for path in sorted(bundle.glob("train-*"))]
holdout = shard(bundle / "holdout" if (bundle / "holdout").is_dir() else bundle / "holdout.tar")
if len(training) != 4:
    raise SystemExit(f"Expected four training shards, found {len(training)}.")
if not torch.cuda.is_available():
    raise SystemExit("This training job requires a Kaggle GPU.")
print(f"Training on {torch.cuda.get_device_name(0)}.", flush=True)

checkpoint = working / "gga-action-kaggle-v1.pt"
candidate = working / "gga-action-kaggle-v1.partial.pt"
common = ["--image-size", "96", "--batch-size", "32", "--workers", "0", "--device", "cuda"]
env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "2"}

with (working / "training.log").open("w", encoding="utf-8") as log:
    args = [
        sys.executable, "-u", str(bundle / "train_action_model.py"),
        "--train-shards", *map(str, training), "--val-shards", str(holdout),
        "--init-checkpoint", str(bundle / "baseline.pt"), "--epochs", "8",
        "--learning-rate", "3e-5", "--batch-size", "16", "--max-batches", "16", "--save", str(candidate),
        *common,
    ]
    with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, env=env) as process:
        for line in process.stdout:
            log.write(line)
            log.flush()
            print(line, end="", flush=True)
        code = process.wait()
        if code:
            raise subprocess.CalledProcessError(code, args)
candidate.replace(checkpoint)
print(f"Checkpoint saved to {checkpoint}.", flush=True)
