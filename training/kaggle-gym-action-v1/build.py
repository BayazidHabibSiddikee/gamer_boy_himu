"""Build a self-contained CPU Kaggle fine-tuning notebook; does no training."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent
META = json.loads((HERE / 'kernel-metadata.json').read_text())


def cell(kind, source):
    value = dict(cell_type=kind, metadata={}, source=source.splitlines(keepends=True))
    if kind == 'code':
        value.update(execution_count=None, outputs=[])
    return value


def code(source):
    return cell('code', source)


cells = [
    cell('markdown', """# GGA Gym Action Fine-Tune V2

This is a small CPU experiment on Kaggle. It fine-tunes the existing action
checkpoint on the 12 clean, reviewable Gym training episodes. Bubble Merge and
Paddle Duel stay held out. The notebook reports action-tool agreement by game;
it does not submit a competition entry or claim a gameplay-score improvement.

The Gym teachers are scripted agents, not human play. The goal is to measure
whether their visual/action signals transfer at all. The action model's key
vocabulary includes `z`, and the old key head is reset during fine-tuning.
V2 uses clipped inverse-frequency tool weights and selects by macro accuracy over
the held-out games, addressing V1's collapse to the majority `skip` action.
"""),
    code("""from pathlib import Path
import json, os, tarfile, zipfile, io, subprocess, sys
import torch
from torch.utils.data import DataLoader

INPUT = Path('/kaggle/input')
WORK = Path('/kaggle/working/gga-gym-action-v2')
WORK.mkdir(parents=True, exist_ok=True)

def find_manifest():
    for path in INPUT.rglob('manifest.json'):
        try:
            rows = json.loads(path.read_text())
        except Exception:
            continue
        if isinstance(rows, list) and rows and 'review_for_imitation' in rows[0]:
            return path, rows
    raise FileNotFoundError('Gym demonstration manifest is missing')

manifest_path, manifest = find_manifest()
checkpoint_paths = list(INPUT.rglob('gga-action-control.pt'))
if len(checkpoint_paths) != 1:
    raise RuntimeError(f'Expected one V12 action checkpoint, found {len(checkpoint_paths)}')
init_checkpoint = checkpoint_paths[0]
train_episodes = [r for r in manifest if r.get('split') == 'train' and
                  r.get('review_for_imitation') and not r.get('error') and not r.get('duplicate')]
val_episodes = [r for r in manifest if r.get('split') == 'validation' and
                r.get('review_for_imitation') and not r.get('error') and not r.get('duplicate')]
if len(train_episodes) != 12 or len(val_episodes) != 3:
    raise RuntimeError(f'Unexpected reviewed split: train={len(train_episodes)} val={len(val_episodes)}')
print('manifest=', manifest_path)
print('checkpoint=', init_checkpoint)
print('training episodes=', len(train_episodes), 'held-out episodes=', len(val_episodes))
"""),
]

# The Kaggle notebook carries the exact training sources, so it does not rely
# on a local checkout or internet access at runtime.
for source_name in ('action_model.py', 'train_action_model.py'):
    source = (TRAINING / source_name).read_text()
    cells.append(code(
        "from pathlib import Path\n"
        f"Path('/kaggle/working/{source_name}').write_text({json.dumps(source)})\n"
        f"print('staged {source_name}')\n"
    ))

cells += [
    cell('markdown', '## Convert only reviewed episodes into streamed training shards'),
    code("""def add_bytes(archive, name, payload):
    member = tarfile.TarInfo(name)
    member.size = len(payload)
    member.mtime = 0
    archive.addfile(member, io.BytesIO(payload))

def pack_episode(row, split):
    source_zip = manifest_path.parent / row['file']
    destination = WORK / f"{split}-{row['game']}-{row['seed']}.tar"
    count = 0
    with zipfile.ZipFile(source_zip) as source, tarfile.open(destination, 'w') as tar:
        brief = json.loads(source.read('brief.json'))
        width, height = map(int, brief.get('viewport', [640, 480]))
        for line in source.read('steps.jsonl').splitlines():
            if not line:
                continue
            step = json.loads(line)
            if step.get('accepted') is False or step.get('error') or step.get('perturbed'):
                continue
            sent = step.get('sent') or {}
            if not sent.get('tool') or not step.get('image'):
                continue
            image = source.read(step['image'])
            action = dict(tool=sent['tool'], params=sent.get('params') or {},
                          width=width, height=height, game_id='unknown',
                          policy='gym_teacher', policy_version='gym-demo-v1',
                          sample_game=row['game'])
            key = f"{row['game']}-{row['seed']}-{count:06d}"
            add_bytes(tar, key + '.jpg', image)
            add_bytes(tar, key + '.json', json.dumps(action).encode('utf-8'))
            count += 1
    if count == 0:
        raise RuntimeError(f'No usable decisions in {source_zip.name}')
    return destination, count

train_shards, val_shards = [], []
for row in train_episodes:
    shard, count = pack_episode(row, 'train')
    train_shards.append(shard)
for row in val_episodes:
    shard, count = pack_episode(row, 'val')
    val_shards.append(shard)
print('train shards=', len(train_shards), 'validation shards=', len(val_shards))
print('packed bytes=', sum(p.stat().st_size for p in train_shards + val_shards))
"""),
    cell('markdown', '## Baseline and fine-tuning'),
    code("""from action_model import ActionCNN, TarActionDataset

IMAGE_SIZE = 96
BATCH_SIZE = 32

def tool_score(model, shard):
    dataset = TarActionDataset([str(shard)], image_size=IMAGE_SIZE)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, num_workers=0)
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for batch in loader:
            output = model(batch['image'], batch['game'])
            correct += int((output['tool'].argmax(dim=1) == batch['tool']).sum())
            total += int(batch['tool'].numel())
    return correct, total

def load_baseline(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    model = ActionCNN(num_keys=len(checkpoint['keys']))
    model.load_state_dict(checkpoint['model'])
    return model

baseline = load_baseline(init_checkpoint)
baseline_scores = {}
for shard in val_shards:
    correct, total = tool_score(baseline, shard)
    game = shard.name.split('-', 2)[1]
    baseline_scores[game] = [correct, total]
    print(f'baseline_game={game} tool_accuracy={correct / max(1,total):.4f} samples={total}')

command = [sys.executable, '/kaggle/working/train_action_model.py',
           '--train-shards', *map(str, train_shards),
           '--val-shards', *map(str, val_shards),
           '--init-checkpoint', str(init_checkpoint), '--reset-key-head',
           '--epochs', '8', '--learning-rate', '1e-5', '--balance-tools', '--select-by-game',
           '--batch-size', str(BATCH_SIZE),
           '--image-size', str(IMAGE_SIZE), '--workers', '0', '--device', 'cpu',
           '--seed', '1337', '--save', str(WORK / 'gga-gym-action-v2.pt')]
print('Training V2 on Kaggle CPU; no local training and no GPU requested.')
subprocess.run(command, check=True)

candidate_path = WORK / 'gga-gym-action-v2.pt'
candidate = ActionCNN()
candidate.load_state_dict(torch.load(candidate_path, map_location='cpu', weights_only=False)['model'])
candidate_scores = {}
for shard in val_shards:
    correct, total = tool_score(candidate, shard)
    game = shard.name.split('-', 2)[1]
    candidate_scores[game] = [correct, total]
    print(f'candidate_game={game} tool_accuracy={correct / max(1,total):.4f} samples={total}')

def macro(scores):
    return sum(correct / max(1, total) for correct, total in scores.values()) / max(1, len(scores))

report = dict(train_episodes=len(train_episodes), validation_episodes=len(val_episodes),
              baseline=baseline_scores, candidate=candidate_scores,
              baseline_macro_tool_accuracy=macro(baseline_scores),
              candidate_macro_tool_accuracy=macro(candidate_scores),
              macro_delta=macro(candidate_scores) - macro(baseline_scores),
              checkpoint=str(candidate_path))
(WORK / 'report.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
"""),
]

notebook = dict(nbformat=4, nbformat_minor=4, cells=cells, metadata={
    'kernelspec': dict(display_name='Python 3', language='python', name='python3'),
    'language_info': dict(name='python'),
})
(HERE / META['code_file']).write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + '\n')
print(META['id'], len(cells), 'cells')
