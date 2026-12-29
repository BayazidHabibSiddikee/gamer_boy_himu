"""Read only Kaggle inputs. Training and held-out streams are never concatenated."""
from pathlib import Path
from collections import defaultdict
import hashlib
import io
import zipfile
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

ROOT, OUT = Path('/kaggle/input'), Path('/kaggle/working')
if not ROOT.is_dir() or not OUT.is_dir() or not Path('/kaggle').is_dir():
    raise RuntimeError('Training requires a Kaggle notebook.')
torch.set_num_threads(2)
torch.manual_seed(417)
np.random.seed(417)
SAMPLES = {'asteroid_capitalist','blarglike','off_line','cavebots'}
HOLD = {'bubble_merge','paddle_duel'}
TRAIN = {'bullet_storm','vector_rocks','brick_breaker','falling_blocks',
         'fair_mines','rooftop_runner','sunset_racer','tower_guard'}
examples = defaultdict(list)
audit = []
train_frames = set()
overlap_counts = Counter()


def record(split, game, stream, observations):
    """Form candidates before reading the action label. Never carry state across games."""
    memory = Memory()
    seen, n = 0, 0
    for rgb, w, h, pending, action, restart in observations:
        if restart:
            memory = Memory()
        ident = hashlib.sha256(rgb.tobytes()).digest()
        if split == 'train':
            train_frames.add(ident)
        elif ident in train_frames:
            overlap_counts[split] += 1
            memory = Memory()
            continue
        screen = view(rgb)
        if len(memory.history) >= 4:
            rows, acts = memory.candidates(screen, w, h, pending)
            keys = [signature(a) for a in acts]
            truth = signature(action)
            label = keys.index(truth) if truth in keys else LIMIT
            examples[split].append((game, rows, label, action['tool'], point(action) is not None))
            seen += int(label < LIMIT)
            n += 1
        memory.remember(screen, action)
    audit.append(dict(split=split, game=game, stream=stream, scored=n, retrievable=seen))


def sample_rows(path, split):
    # The original data keeps one representative key and button per sequence.
    # These abbreviated labels measure retrieval only, never exact full program replay.
    with np.load(path, allow_pickle=False) as d:
        rgb, sources, games = d['frames'], d['sources'].tolist(), d['games'].tolist()
        labels = [json.loads(s) for s in d['actions']]
    if set(games) != SAMPLES:
        raise ValueError('Unexpected sample game coverage')
    def stream(index):
        for i in index:
            t, k, x, y, ms, b = labels[i]
            p = {}
            if k:
                p['key'] = k
            if b:
                p['button'] = b
            if x >= 0 and y >= 0:
                p.update(x=round(x*960), y=round(y*640))
            if ms:
                p['duration_ms'] = ms
            cur, prior = rgb[i,:,:,:3], rgb[i,:,:,3:]
            # This archive omits some rows. Reset on any gap in adjacent frames.
            reset = i == 0 or not np.array_equal(prior, rgb[i-1,:,:,:3])
            yield cur,960,640,0.,dict(tool=t, params=p),reset
    by_stream = defaultdict(list)
    for i,key in enumerate(zip(sources,games)):
        by_stream[key].append(i)
    for (src, game), idx in by_stream.items():
        record(split,game,src,stream(idx))
    return set(sources)


def gym_rows(folder, split):
    meta = json.loads((folder/'collection.json').read_text())
    manifest = json.loads((folder/'manifest.json').read_text())
    expected = {(g,k) for g in TRAIN | HOLD for k in (101,509,1237)}
    if (len(manifest)!=len(expected) or {(r['game'],r['seed']) for r in manifest}!=expected
            or set(meta['held_out']) != HOLD):
        raise ValueError('Collection is incomplete or uses a different split')
    def stream(get):
        w,h = json.loads(get('brief.json'))['viewport']
        before = -1
        for line in get('steps.jsonl').splitlines():
            r = json.loads(line)
            if not r['accepted'] or r['perturbed'] or r['sent'] != r['suggestion']:
                raise ValueError('Unexpected rejected or perturbed decision')
            if r['frame'] <= before or r['applied_frame'] < r['frame']:
                raise ValueError('Unordered observation or application frames')
            before = r['frame']
            with Image.open(io.BytesIO(get(r['image']))) as image:
                rgb = np.array(image.convert('RGB').resize((96,64)))
            yield rgb,w,h,r['pending_seconds'],r['sent'],False
    for r in manifest:
        g = r['game']
        if (g in HOLD) != (r['split']=='validation'):
            raise ValueError('Reserved game crossed splits')
        if g not in (TRAIN if split=='train' else HOLD):
            continue
        if r['noise'] or r['error'] or r['duplicate'] or r['rejected'] or r['perturbed']:
            continue
        # Never select validation runs based on success or final score.
        if split=='train' and not r['review_for_imitation']:
            continue
        path = folder / r['file']
        name = path.stem
        if path.is_file():
            with zipfile.ZipFile(path) as z:
                record(split,g,name,stream(z.read))
        else:
            expanded = path.with_suffix('')
            if not (expanded/'steps.jsonl').is_file():
                raise FileNotFoundError(f'Missing {name} archive or extracted folder')
            record(split,g,name,stream(lambda f:(expanded/f).read_bytes()))
        print(split,name,audit[-1]['scored'],flush=True)
    actual = {e[0] for e in examples[split]}
    missing = (TRAIN if split=='train' else HOLD) - actual
    if missing:
        print('No usable clean traces for',sorted(missing),flush=True)
    if split!='train' and missing:
        raise RuntimeError('Both reserved games are required')
    if split=='train' and len(missing)>2:
        raise RuntimeError('Insufficient Gym coverage for cross-game training')


source, = ROOT.rglob('gga-temporal-traces-v1/train.npz')
training_sources = sample_rows(source, 'train')
if USE_GYM:
    manifest_path, = ROOT.rglob('demonstrations/manifest.json')
    gym_rows(manifest_path.parent,'train')
if sample_rows(source.with_name('holdout.npz'), 'samples') & training_sources:
    raise RuntimeError('Reused a training source in the holdout')
if USE_GYM:
    gym_rows(manifest_path.parent,'unseen')
print('Excluded identical train frames',dict(overlap_counts))
print('Decisions by split', {s:dict(Counter(x[0] for x in rows)) for s,rows in examples.items()})
(OUT/'streams.json').write_text(json.dumps(audit,indent=2))
