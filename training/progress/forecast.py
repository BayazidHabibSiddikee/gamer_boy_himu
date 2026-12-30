"""Forecast whether the next 15 seconds will improve the best practice score."""
from pathlib import Path

INPUT = Path('/kaggle/input')
WORK = Path('/kaggle/working')
if not (INPUT.is_dir() and WORK.is_dir()):
    raise SystemExit('Run this experiment on Kaggle CPU.')

from collections import Counter
import json
import os

for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


def features(rows, pictures):
    """Only observations and actions available at prediction time."""
    views = np.stack(pictures)
    changes = np.abs(np.diff(views, axis=0))
    motion = changes.mean(axis=(1, 2))
    actions = [json.dumps([r['tool'], r['params']], sort_keys=True)
               for r in rows if r['tool'] != 'skip']
    n = max(len(actions), 1)
    return dict(motion=motion.mean(), peak=motion.max(),
                quiet=(motion < .002).mean(), area=(changes > .05).mean(),
                net=np.abs(views[-1] - views[0]).mean(),
                repeated=max(Counter(actions).values(), default=0) / n,
                variety=len(set(actions)) / n, active=len(actions) / len(rows),
                controller=np.mean([r['mode'] == 'ctl' for r in rows]),
                waiting=np.mean([r['mode'] == 'turn-wait' for r in rows]),
                committed=np.mean([r['mode'] == 'commit' for r in rows]))


def windows(folder, episode):
    with (folder/'steps.jsonl').open() as stream:
        rows = [json.loads(line) for line in stream]
    times = np.array([r['seconds'] for r in rows])
    if len(rows) != episode['decisions'] or np.any(np.diff(times) < 0):
        raise ValueError(f'Invalid trace in {folder.name}')
    # Use disjoint 30-second blocks. No feature spans the forecast interval.
    for start in range(0, episode['seconds'], 30):
        i, j, k = times.searchsorted([start, start+15, start+30])
        if i == j or j == k or times[j-1] < start+13 or times[k-1] < start+28:
            continue
        # Best score is used only to define labels. Ignore missing readings.
        before, after = (rows[idx]['best_at_receipt'] for idx in (j-1, k-1))
        if before is None or after is None or after < before:
            continue
        pictures = []
        for row in rows[i:j]:
            if row['jpeg']:
                with Image.open(folder/row['jpeg']) as img:
                    pictures.append(np.asarray(img.convert('L').resize((96,54),
                                      Image.Resampling.BILINEAR), dtype=np.float32) / 255)
        if len(pictures) >= 6:
            yield features(rows[i:j], pictures), int(after > before)


def fit(x, y, groups):
    # Give each game equal influence regardless of the number of valid windows.
    counts = Counter(groups)
    weights = np.array([len(groups) / (len(counts) * counts[g]) for g in groups])
    scaler = StandardScaler().fit(x, sample_weight=weights)
    model = LogisticRegression(C=.1, max_iter=500).fit(
        scaler.transform(x), y, sample_weight=weights)
    return scaler, model


def main():
    manifest, = INPUT.rglob('episodes.json')
    episodes = json.loads(manifest.read_text())
    ids = {(e['game'],e['seed'],e['arm']) for e in episodes}
    games = sorted({e['game'] for e in episodes})
    expected = {(g,s,a) for g in games for s in (2027,2369) for a in ('v2','v6')}
    if (len(games)!=8 or ids!=expected or len(episodes)!=32 or
            any(e['error'] or e['seconds']!=600 for e in episodes)):
        raise ValueError('Expected the complete sustain V1 collection')
    samples = []
    for e in episodes:
        name = '{game}-{seed}-{arm}'.format(**e)
        folder = manifest.parent/'episodes'/name
        blocks = list(windows(folder, e))
        samples.extend((e['game'],name,obs,target) for obs,target in blocks)
        print(name, len(blocks), 'usable blocks', flush=True)
    names = list(samples[0][2])
    x = np.array([list(obs.values()) for _,_,obs,_ in samples], dtype=float)
    y = np.array([target for *_,target in samples])
    groups = np.array([g for g,*_ in samples])
    sessions = np.array([s for _,s,*_ in samples])
    result = dict(episodes=len(episodes), blocks=len(y), gains=int(y.sum()), games={})
    for game in games:
        train = groups != game
        scaler, model = fit(x[train], y[train], groups[train])
        scores = model.predict_proba(scaler.transform(x[~train]))[:,1]
        target = y[~train]
        runs = sessions[~train]
        motion = x[~train, names.index('motion')]
        # Rank intervals within the same run. A game-specific score rate or
        # consistently superior policy cannot by itself improve this metric.
        aucs = []
        for run in sorted(set(runs)):
            mask = runs == run
            if len(set(target[mask])) < 2:
                continue
            aucs.append([roc_auc_score(target[mask], values[mask])
                         for values in (scores, motion)])
        row = dict(blocks=len(target), gains=int(target.sum()), ranked_runs=len(aucs))
        if aucs:
            row.update(auc=float(np.mean(aucs,axis=0)[0]),
                       motion_auc=float(np.mean(aucs,axis=0)[1]))
        result['games'][game] = row
        print(game, row, flush=True)
    valid = [r for r in result['games'].values() if r['ranked_runs']]
    if valid:
        for key in ('auc','motion_auc'):
            result[key] = float(np.mean([r[key] for r in valid]))
    result['games_ranked'] = len(valid)
    result['runs_ranked'] = sum(r['ranked_runs'] for r in valid)
    (WORK/'forecast-report.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result), flush=True)
    # Save a research artifact separately from the held-out predictions.
    scaler, model = fit(x,y,groups)
    weights = dict(features=names, mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                   coefficients=model.coef_[0].tolist(), intercept=float(model.intercept_[0]))
    (WORK/'forecast-weights.json').write_text(json.dumps(weights,indent=2))


if __name__ == '__main__':
    main()
