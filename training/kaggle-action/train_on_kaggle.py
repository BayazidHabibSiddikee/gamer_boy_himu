"""GPU visual pretraining on intact harvest frames, then curated action fine-tuning."""

import os
import tempfile
import hashlib
import subprocess
import sys
import tarfile
from pathlib import Path

import torch

working = Path("/kaggle/working")
input_root = Path("/kaggle/input")


def input_dataset(name: str) -> Path:
    # Kaggle usually mounts datasets directly under /kaggle/input, but some
    # interactive sessions put them below an owner/datasets directory.
    frontier = [input_root]
    for _ in range(4):
        matches = []
        next_frontier = []
        for parent in frontier:
            try:
                children = list(parent.iterdir())
            except OSError:
                continue
            for path in children:
                if not path.is_dir():
                    continue
                if path.name == name:
                    matches.append(path)
                else:
                    next_frontier.append(path)
        if matches:
            unique = sorted({path.resolve() for path in matches})
            if len(unique) == 1:
                return unique[0]
            raise SystemExit(f"Found multiple Kaggle input directories named {name}: {unique}")
        frontier = next_frontier
        if not frontier:
            break
    visible = []
    try:
        visible = [path.name for path in input_root.iterdir()]
    except OSError:
        pass
    raise SystemExit(
        f"Could not find Kaggle input directory {name}. Visible /kaggle/input entries: {visible}")


def pack(folder, target, excluded=None):
    images = {f.stem: f for f in folder.glob("*.jpg")}
    labels = {f.stem: f for f in folder.glob("*.json")}
    if images.keys() != labels.keys():
        raise SystemExit(f"Image/label mismatch in {folder}")
    count = 0
    with tarfile.open(target, "w") as archive:
        for key, image in sorted(images.items()):
            if excluded is not None and hashlib.sha256(image.read_bytes()).digest() in excluded:
                continue
            for file in (image, labels[key]):
                archive.add(file, arcname=file.name)
            count += 1
    if not count:
        raise SystemExit(f"No usable pairs in {folder}")
    return count


if not torch.cuda.is_available():
    raise SystemExit("Kaggle GPU required")
device = "cuda"
print("Cloud accelerator", torch.cuda.get_device_name(0), flush=True)
action_bundle = input_dataset("gga-action-training-inputs-v1")
visual_bundle = input_dataset("gga-harvest-visual-pretraining-v1")
for name in ("action_model.py", "train_action_model.py", "pretrain_visual.py",
             "evaluate_action_model.py", "seed-diverse.pt"):
    if not (action_bundle / name).is_file():
        raise SystemExit(f"Missing {name} in {action_bundle}")

scratch = tempfile.TemporaryDirectory(prefix="gga-")
root = Path(scratch.name)
holdout = root / "holdout.tar"
validation = action_bundle / "holdout"
if pack(validation, holdout) != 949:
    raise SystemExit("Incomplete validation split")
excluded = {hashlib.sha256(f.read_bytes()).digest() for f in validation.glob("*.jpg")}
training = []
for index in range(4):
    source, = action_bundle.glob(f"train-{index}-*")
    target = root / (source.name + ".tar")
    count = pack(source, target, excluded)
    print("training shard", source.name, "after excluding validation images", count, flush=True)
    training.append(target)

shard_dir = root / "visual"
shard_dir.mkdir()
visual = visual_bundle / "harvest-visual-shards-400"
expected = {Path(line).stem for line in (visual_bundle / "files.list").read_text().splitlines()
            if line.strip()} - {f"w{i}_001000" for i in range(4)}
missing = expected - {p.name for p in visual.iterdir() if p.is_dir()}
if missing or not expected:
    raise SystemExit(f"Missing nonempty visual shards {sorted(missing)}")
shard_count = len(expected)
pairs = 0
for index, name in enumerate(sorted(expected), 1):
    pairs += pack(visual / name, shard_dir / (name + ".tar"))
    if index % 25 == 0 or index == shard_count:
        print(f"packed_shards={index} visual_pairs={pairs}", flush=True)

env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "2"}
visual_checkpoint = working / "gga-harvest-vicreg-v1.pt"
candidate = working / "gga-action-vicreg-finetuned-v1.partial.pt"
checkpoint = working / "gga-action-vicreg-finetuned-v1.pt"
common = ["--image-size", "96", "--device", device]

pretrain = [
    sys.executable, "-u", str(action_bundle / "pretrain_visual.py"),
    "--shards", str(shard_dir / "*.tar"), "--save", str(visual_checkpoint),
    "--epochs", "1", "--batch-size", "64", "--workers", "2",
    *common,
]
with (working / "training.log").open("w", encoding="utf-8") as log:
    for line in ("Visual pretraining uses only frames from the random-policy corpus; "
                 "random actions are not behavior-cloning targets.\n",
                 f"sampled_healthy_shards={shard_count}\n"):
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

    for name in ("seed-diverse.pt",):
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

    def fit(output, extra):
        args = [
            sys.executable, "-u", str(action_bundle / "train_action_model.py"),
            "--train-shards", *map(str, training), "--val-shards", str(holdout),
            "--init-checkpoint", str(action_bundle / "seed-diverse.pt"),
            *extra,
            "--epochs", "8", "--learning-rate", "1e-4", "--batch-size", "16",
            "--workers", "0", "--balance-games", "--save", str(output), *common,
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

    fit(working / "gga-action-control.pt", [])
    fit(candidate, ["--init-encoder-checkpoint", str(visual_checkpoint)])

candidate.replace(checkpoint)
print(f"Checkpoint saved to {checkpoint}.", flush=True)
