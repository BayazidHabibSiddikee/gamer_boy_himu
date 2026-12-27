"""GPU visual pretraining on intact harvest frames, then curated action fine-tuning."""

import os
import tempfile
import hashlib
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import torch

working = Path("/kaggle/working")
input_root = Path("/kaggle/input")
started = time.monotonic()
log_path = working / "training.log"


def status(message: str) -> None:
    line = f"elapsed_s={time.monotonic() - started:.0f} {message}"
    print(line, flush=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(line + "\n")
        log.flush()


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
    pack_started = time.monotonic()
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
    status(f"stage=packed source={folder.name} pairs={count} "
           f"pack_elapsed_s={time.monotonic() - pack_started:.1f}")
    if not count:
        raise SystemExit(f"No usable pairs in {folder}")
    return count


if not torch.cuda.is_available():
    raise SystemExit("Kaggle GPU required")
device = "cuda"
log_path.parent.mkdir(parents=True, exist_ok=True)
log_path.write_text("", encoding="utf-8")
status(f"stage=worker_started accelerator={torch.cuda.get_device_name(0)}")
status("stage=locating_attached_datasets")
action_bundle = input_dataset("gga-action-training-inputs-v1")
visual_bundle = input_dataset("gga-harvest-visual-pretraining-v1")
status(f"stage=inputs_found action={action_bundle} visual={visual_bundle}")
for name in ("action_model.py", "train_action_model.py", "pretrain_visual.py",
             "evaluate_action_model.py", "seed-diverse.pt"):
    if not (action_bundle / name).is_file():
        raise SystemExit(f"Missing {name} in {action_bundle}")

scratch = tempfile.TemporaryDirectory(prefix="gga-")
root = Path(scratch.name)
status(f"stage=staging_action_data scratch={root}")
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
        status(f"stage=visual_staging packed_shards={index}/{shard_count} "
               f"visual_pairs={pairs}")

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
status(f"stage=visual_pretraining_start shard_count={shard_count} "
       f"visual_pairs={pairs} batch_size=64")
with (working / "training.log").open("a", encoding="utf-8") as log:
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
    status("stage=visual_pretraining_complete")

    for name in ("seed-diverse.pt",):
        status(f"stage=baseline_evaluation_start checkpoint={name}")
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
        status(f"stage=baseline_evaluation_complete checkpoint={name}")

    def fit(output, extra):
        status(f"stage=action_finetuning_start output={output.name}")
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
        status(f"stage=action_finetuning_complete output={output.name}")

    fit(working / "gga-action-control.pt", [])
    fit(candidate, ["--init-encoder-checkpoint", str(visual_checkpoint)])

candidate.replace(checkpoint)
status(f"stage=checkpoint_saved path={checkpoint}")
