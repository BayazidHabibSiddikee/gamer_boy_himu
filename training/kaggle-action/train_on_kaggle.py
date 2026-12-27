"""GPU visual pretraining on intact harvest frames, then curated action fine-tuning."""

import os
import subprocess
import sys
import tarfile
from pathlib import Path

import torch

working = Path("/kaggle/working")
input_root = Path("/kaggle/input")


def input_dataset(name: str) -> Path:
    matches = [path for path in input_root.iterdir()
               if path.is_dir() and path.name == name]
    if len(matches) != 1:
        raise SystemExit(f"Expected one Kaggle input directory named {name}; found {matches}")
    return matches[0]


action_bundle = input_dataset("gga-action-training-inputs-v1")
visual_bundle = input_dataset("gga-gameplay-visual-sample-december-2026")
archive_path = visual_bundle / "harvest-visual-shards-400.tar"
if not archive_path.is_file():
    raise SystemExit(f"Missing intact harvest archive: {archive_path}")

shard_dir = working / "harvest-healthy-shards"
shard_dir.mkdir(parents=True, exist_ok=True)
with tarfile.open(archive_path, "r:") as archive:
    members = [member for member in archive if member.isfile() and
               Path(member.name).name == member.name and member.name.endswith(".tar")]
    if len(members) != 400:
        raise SystemExit(f"Expected 400 sampled clean shards, found {len(members)}")
    print(f"Extracting {len(members)} evenly sampled, integrity-audited shards.", flush=True)
    for index, member in enumerate(members, 1):
        source = archive.extractfile(member)
        if source is None:
            continue
        destination = shard_dir / member.name
        with destination.open("wb") as output:
            while chunk := source.read(8 * 1024 * 1024):
                output.write(chunk)
        if index % 250 == 0:
            print(f"extracted_shards={index}", flush=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    print(f"Cloud accelerator: {torch.cuda.get_device_name(0)}", flush=True)
else:
    raise SystemExit("This full-data run requires a Kaggle GPU; CPU training is disabled.")

env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "2"}
visual_checkpoint = working / "gga-harvest-vicreg-v1.pt"
candidate = working / "gga-action-vicreg-finetuned-v1.partial.pt"
checkpoint = working / "gga-action-vicreg-finetuned-v1.pt"
common = ["--image-size", "96", "--device", device]

pretrain = [
    sys.executable, "-u", str(action_bundle / "pretrain_visual.py"),
    "--shards", str(shard_dir / "*.tar"), "--save", str(visual_checkpoint),
    "--epochs", "1", "--batch-size", "64", "--workers", "2",
    "--max-samples", "100000", *common,
]
with (working / "training.log").open("w", encoding="utf-8") as log:
    for line in ("Visual pretraining uses only frames from the random-policy corpus; "
                 "random actions are not behavior-cloning targets.\n",
                 f"sampled_healthy_shards={len(members)}\n"):
        log.write(line)
        print(line, end="", flush=True)
    with subprocess.Popen(pretrain, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, env=env) as process:
        for line in process.stdout:
            log.write(line)
            log.flush()
            print(line, end="", flush=True)
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, pretrain)

    training = sorted(action_bundle.glob("train-*.tar"))
    holdout = action_bundle / "holdout.tar"
    if len(training) != 4 or not holdout.is_file():
        raise SystemExit("Curated action train/holdout shards are incomplete.")

    for name in ("baseline.pt", "seed-diverse.pt"):
        args = [sys.executable, "-u", str(action_bundle / "evaluate_action_model.py"),
                "--checkpoint", str(action_bundle / name), "--shards", str(holdout),
                *common, "--batch-size", "32", "--workers", "0"]
        log.write(f"\n=== holdout evaluation: {name} ===\n")
        log.flush()
        with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, env=env) as process:
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, args)

    args = [
        sys.executable, "-u", str(action_bundle / "train_action_model.py"),
        "--train-shards", *map(str, training), "--val-shards", str(holdout),
        "--init-checkpoint", str(action_bundle / "seed-diverse.pt"),
        "--init-encoder-checkpoint", str(visual_checkpoint),
        "--epochs", "8", "--learning-rate", "1e-5", "--batch-size", "16",
        "--workers", "0", "--balance-games", "--save", str(candidate), *common,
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
