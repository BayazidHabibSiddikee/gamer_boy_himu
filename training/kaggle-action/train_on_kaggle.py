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


def materialize_tar(source: Path, destination: Path) -> Path:
    """Kaggle may expand uploaded tar files into folders; rebuild a shard lazily."""
    if source.is_file():
        return source
    if not source.is_dir():
        raise SystemExit(f"Missing Kaggle shard input: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(destination, "w") as archive:
        for item in sorted(source.rglob("*")):
            if item.is_file():
                archive.add(item, arcname=item.relative_to(source))
    if destination.stat().st_size == 0:
        raise SystemExit(f"Kaggle shard folder is empty: {source}")
    return destination


action_bundle = input_dataset("gga-action-training-inputs-v1")
visual_bundle = input_dataset("gga-harvest-visual-pretraining-v1")

shard_dir = working / "harvest-healthy-shards"
shard_dir.mkdir(parents=True, exist_ok=True)
unpacked_root = visual_bundle / "harvest-visual-shards-400"
if unpacked_root.is_dir():
    shard_folders = sorted(path for path in unpacked_root.iterdir() if path.is_dir())
    if not shard_folders:
        raise SystemExit(f"No unpacked clean shards found under {unpacked_root}")
    expected_file = visual_bundle / "files.list"
    if expected_file.is_file():
        expected = {Path(name.strip()).stem for name in expected_file.read_text().splitlines()
                    if name.strip()}
        mounted = {folder.name for folder in shard_folders}
        missing = sorted(expected - mounted)
        print(f"visual_shard_manifest={len(expected)} mounted={len(mounted)} "
              f"missing={missing}", flush=True)
    else:
        print(f"visual_shard_manifest=unavailable mounted={len(shard_folders)}", flush=True)
    print(f"Packing {len(shard_folders)} integrity-audited Kaggle folders as streaming shards.",
          flush=True)
    shard_count = 0
    image_pair_count = 0
    for folder in shard_folders:
        entries = sorted(item for item in folder.rglob("*") if item.is_file())
        image_count = sum(item.suffix.lower() == ".jpg" for item in entries)
        json_count = sum(item.suffix.lower() == ".json" for item in entries)
        if image_count == 0 or image_count != json_count:
            print(f"skipping_incomplete_shard={folder.name} jpg={image_count} json={json_count}",
                  flush=True)
            continue
        target = shard_dir / f"{folder.name}.tar"
        with tarfile.open(target, "w") as archive:
            for item in entries:
                archive.add(item, arcname=item.relative_to(folder))
        shard_count += 1
        image_pair_count += image_count
        if shard_count % 100 == 0:
            print(f"packed_shards={shard_count} image_pairs={image_pair_count}", flush=True)
    if shard_count == 0:
        raise SystemExit("No mounted visual shard passed the image/JSON pair check.")
    print(f"visual_shards_ready={shard_count} image_pairs={image_pair_count}", flush=True)
else:
    archive_path = visual_bundle / "harvest-healthy-shards.tar"
    if not archive_path.is_file():
        raise SystemExit(f"Missing clean harvest folders and archive in {visual_bundle}")
    with tarfile.open(archive_path, "r:") as archive:
        members = [member for member in archive if member.isfile() and
                   Path(member.name).name == member.name and member.name.endswith(".tar")]
        if len(members) != 400:
            raise SystemExit(f"Expected 400 sampled clean shards, found {len(members)}")
        for index, member in enumerate(members, 1):
            source = archive.extractfile(member)
            if source is None:
                continue
            destination = shard_dir / member.name
            with destination.open("wb") as output:
                while chunk := source.read(8 * 1024 * 1024):
                    output.write(chunk)
            if index % 100 == 0:
                print(f"extracted_shards={index}", flush=True)
    shard_count = len(members)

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

    train_sources = sorted(path for path in action_bundle.glob("train-*")
                           if path.is_file() or path.is_dir())
    training = [materialize_tar(path, shard_dir / "curated" / f"{path.stem}.tar")
                for path in train_sources]
    holdout_source = (action_bundle / "holdout.tar"
                      if (action_bundle / "holdout.tar").exists()
                      else action_bundle / "holdout")
    holdout = materialize_tar(holdout_source, shard_dir / "curated" / "holdout.tar")
    if len(training) != 4:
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
