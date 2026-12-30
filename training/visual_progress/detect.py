"""Detect recent score gains from screenshots. Offline Kaggle CPU training only."""
from collections import Counter, deque
import io
import json
import os
from pathlib import Path
import zipfile

INPUT = Path('/kaggle/input')
WORK = Path('/kaggle/working')
if not INPUT.is_dir() or not WORK.is_dir() or os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
    raise SystemExit('Run only on Kaggle in the private analysis kernel')
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


def view(image):
    return np.asarray(image.convert('L').resize((160,96),Image.Resampling.BILINEAR),
                      dtype=np.float32)/255


def describe(frames):
    """Ten views, roughly one per second. Use only pixels seen so far."""
    # Each tile has 8x8 pixels. Compare six earlier transitions against
    # the last three. Suppress regions that have been moving constantly.
    v = np.stack(frames).reshape(10,12,8,20,8)
    d = np.abs(np.diff(v,axis=0)).mean(axis=(2,4))
    old, recent = d[:6].mean(axis=0), d[6:].mean(axis=0)
    net = np.abs(v[-1]-v[-4]).mean(axis=(1,3))
    held = np.minimum(net,np.abs(v[-2]-v[-4]).mean(axis=(1,3)))
    rare = held/(old+.01)
    # The nearest earlier view helps distinguish a new state from a return
    # to a familiar screen. No game IDs, clock, controls or scores are inputs.
    history = np.abs(v[:-3]-v[-1]).mean(axis=(2,4))
    nearest = history.min(axis=0)
    result = dict(motion=recent.mean(), ratio=(recent.mean()+.001)/(old.mean()+.001),
                  revisit=history.mean(axis=(1,2)).min(),
                  burst=d[6:].mean(axis=(1,2)).max(),
                  moving=(recent>.02).mean(), newly_active=((old<.01)&(net>.03)).mean(),
                  persistent=(held>.03).mean(), changed=(net>.03).mean())
    for k,m in [('net',net),('stable',held),('rare',rare),('novel',nearest)]:
        edge = np.concatenate((m[:2].ravel(),m[-2:].ravel(),m[2:-2,:3].ravel(),m[2:-2,-3:].ravel()))
        result[k+'_mean'] = m.mean()
        result[k+'_top'] = m[:2].max()
        result[k+'_edge'] = edge.max()
        result[k+'_peak'] = m.max()
        result[k+'_center'] = m[2:-2,3:-3].mean()
    return result


def samples(rows, read, *, gym=False):
    # Scores are for labels only. An input's receipt may be after the image
    # it was decided on, so use only the preceding receipt at each endpoint.
    history = deque(maxlen=10)
    start = 0
    seen = 0
    for i,row in enumerate(rows):
        now = row['elapsed' if gym else 'seconds']
        name = row['image' if gym else 'jpeg']
        if not name or now+1e-6<start:
            continue
        if history and now-history[-1][0]>2.0:
            history.clear()
            seen = 0
        start = now+1.0 if gym else now
        with Image.open(io.BytesIO(read(name))) as img:
            pixels = view(img)
        previous = rows[i-1] if i else None
        value = previous['best_at_receipt'] if previous else None
        history.append((now,pixels,value))
        seen += 1
        if seen<10 or (seen-10)%3:
            continue
        before,after = history[-4][2],history[-1][2]
        if before is None or after is None or after<before:
            continue
        yield now, describe([r[1] for r in history]), int(after>before)


def load_runs():
    manifest, = INPUT.rglob('episodes.json')
    episodes = json.loads(manifest.read_text())
    games = sorted({e['game'] for e in episodes})
    actual = {(e['game'],e['seed'],e['arm']) for e in episodes}
    required = {(g,s,a) for g in games for s in (2027,2369) for a in ('v2','v6')}
    if (len(episodes)!=32 or len(games)!=8 or actual!=required or
            any(e['error'] or e['seconds']!=600 for e in episodes)):
        raise ValueError('Expected all sustain V1 episodes')
    train, external = [], []
    for e in episodes:
        session = '{game}-{seed}-{arm}'.format(**e)
        folder = manifest.parent/'episodes'/session
        with (folder/'steps.jsonl').open() as stream:
            rows = [json.loads(line) for line in stream]
        if len(rows)!=e['decisions']:
            raise ValueError(session)
        items = list(samples(rows,lambda n:(folder/n).read_bytes()))
        train.extend((e['game'],session,*item) for item in items)
        print(session,len(items),'intervals',flush=True)
    # Independent source. Never fit weights, scales or thresholds on Gym.
    gym_games = ('brick_breaker','bubble_merge','bullet_storm','fair_mines',
                 'falling_blocks','paddle_duel','sunset_racer','vector_rocks')
    if set(games).intersection(gym_games):
        raise ValueError('Overlapping game names')
    sample, = INPUT.rglob('demonstrations/brick_breaker-101.zip')
    for game in gym_games:
        for seed in (101,509,1237):
            session = f'{game}-{seed}'
            path = sample.parent/(session+'.zip')
            with zipfile.ZipFile(path) as archive:
                rows = [json.loads(line) for line in archive.read('steps.jsonl').splitlines()]
                if rows[-1]['elapsed']<58 or any(not r['accepted'] for r in rows):
                    raise ValueError(f'Invalid demonstration {session}')
                items = list(samples(rows,archive.read,gym=True))
                external.extend((game,session,*item) for item in items)
            print(session,len(items),'external intervals',flush=True)
    return train, external


def arrays(items):
    x = np.asarray([list(r[3].values()) for r in items],dtype=float)
    y = np.asarray([r[4] for r in items])
    return x,y,np.array([r[0] for r in items])


def fit(x,y,g):
    # Each training game has equal weight and its classes share that weight.
    counts = Counter(zip(g,y))
    weights = np.array([1/counts[k] for k in zip(g,y)])
    weights *= len(y)/weights.sum()
    scaler = StandardScaler().fit(x,sample_weight=weights)
    model = LogisticRegression(C=.03,max_iter=500).fit(scaler.transform(x),y,sample_weight=weights)
    return scaler,model


def evaluate(items, scores):
    x,y,g = arrays(items)
    sessions = np.array([r[1] for r in items])
    times = np.asarray([r[2] for r in items])
    # Only compare windows from the same minute in the same episode. This
    # prevents a general tendency to score early from dominating the metric.
    minute = (times//60).astype(int)
    report = dict(intervals=len(y),gains=int(y.sum()),games={})
    for game in sorted(set(g)):
        runs = []
        eligible = excluded = 0
        for session in sorted(set(sessions[g==game])):
            aucs = []
            for m in sorted(set(minute[sessions==session])):
                mask = (sessions==session)&(minute==m)
                if len(set(y[mask]))<2:
                    excluded += 1
                    continue
                eligible += 1
                aucs.append([roc_auc_score(y[mask],v[mask]) for v in (scores,x[:,0],-times)])
            if aucs:
                runs.append(np.mean(aucs,axis=0))
        row = dict(intervals=int((g==game).sum()),gains=int(y[g==game].sum()),
                   ranked_minutes=eligible,one_class_minutes=excluded,ranked_runs=len(runs))
        if runs:
            row.update(zip(('model','motion','earlier'),map(float,np.mean(runs,axis=0))))
        report['games'][game] = row
    ranked = [r for r in report['games'].values() if r['ranked_runs']]
    report['games_ranked'] = len(ranked)
    report['better_than_motion'] = sum(r['model']>r['motion'] for r in ranked)
    report['macro_auc'] = {k:float(np.mean([r[k] for r in ranked]))
                           for k in ('model','motion','earlier')} if ranked else {}
    return report


def main():
    train, external = load_runs()
    x,y,g = arrays(train)
    scores = np.empty(len(y))
    for game in sorted(set(g)):
        test = g==game
        scaler,model = fit(x[~test],y[~test],g[~test])
        scores[test] = model.predict_proba(scaler.transform(x[test]))[:,1]
    result = dict(sustain=evaluate(train,scores))
    scaler,model = fit(x,y,g)
    new_x,_,_ = arrays(external)
    result['gym'] = evaluate(external,model.predict_proba(scaler.transform(new_x))[:,1])
    weights = dict(features=list(train[0][3]),mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),
                   coefficients=model.coef_[0].tolist(),intercept=float(model.intercept_[0]))
    (WORK/'progress-detector.json').write_text(json.dumps(weights,indent=2)+'\n')
    (WORK/'detector-report.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    main()
