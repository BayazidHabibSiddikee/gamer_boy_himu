"""Can local visual features refine a slightly misplaced click in an unseen game?"""
from pathlib import Path
import os

INPUT = Path('/kaggle/input')
WORK = Path('/kaggle/working')
if not INPUT.is_dir() or not WORK.is_dir() or os.environ.get('KAGGLE_IS_COMPETITION_RERUN'):
    raise SystemExit('Run only in the Kaggle training notebook.')
for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

from collections import Counter
import json
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


# Offset zero comes first so a tie preserves the original pointer.
GRID = np.array(sorted(((x,y) for x in range(-18,19,6) for y in range(-18,19,6)),
                       key=lambda p: p[0]**2+p[1]**2))
PRIOR = (GRID**2).sum(axis=1) / (2*12**2)


def describe(rgb, points):
    # Three scales of local contrast, colour, edge density and symmetry.
    h, w = rgb.shape[:2]
    features = []
    for scale in (1, 3, 7):
        d = np.arange(-4,5)*scale
        x = (points[:,0,None,None]+d[None,None,:]).clip(0,w-1)
        y = (points[:,1,None,None]+d[None,:,None]).clip(0,h-1)
        patch = rgb[y,x].astype(np.float32) / 255
        center = patch[:,3:6,3:6]
        features.extend([patch.std((1,2)), center.std((1,2)),
                         np.abs(center.mean((1,2))-patch.mean((1,2))),
                         np.abs(patch[:,::-1]-patch).mean((1,2)),
                         np.abs(patch[:,:,::-1]-patch).mean((1,2))])
        for axis in (1,2):
            for area in (center,patch):
                features.append(np.abs(np.diff(area,axis=axis)).mean((1,2)))
    return np.concatenate(features,axis=1)


def examples(folder, rng):
    counts = Counter()
    with (folder/'steps.jsonl').open() as stream:
        for line in stream:
            r = json.loads(line)
            if (r['tool']!='click' or not r['ok'] or not r['jpeg']
                    or r['mode']=='opening_or_keep' or r['applied_frame'] is None):
                continue
            p = r['params']
            if p.get('button','left') != 'left':
                continue
            xy = np.array([round(p['x']),round(p['y'])])
            tile = tuple(xy//12)
            if counts[tile] >= 3:
                continue
            with Image.open(folder/r['jpeg']) as img:
                size = np.array(img.size)
                if np.any(xy<0) or np.any(xy>=size):
                    continue
                rgb = np.asarray(img.convert('RGB'))
            counts[tile] += 1
            # Use a continuous error distribution, independent of the search grid.
            shift = np.rint(rng.normal(0,12,size=2)).astype(int)
            noisy = (xy+shift).clip(0,size-1)
            candidates = np.stack((xy,noisy))[:,None,:]+GRID
            valid = ((candidates>=0) & (candidates<size)).all(axis=-1)
            distances = np.linalg.norm(candidates-xy,axis=-1)
            desc = describe(rgb,candidates.reshape(-1,2)).reshape(2,len(GRID),-1)
            yield desc, valid, distances


def train(features, valid, games):
    # Train using only unshifted grids. Balance target vs alternatives per
    # frame and give every training game equal weight.
    counts = Counter(games)
    weights = np.array([1/counts[g] for g in games])[:,None]
    distractors = valid[:,0].copy()
    distractors[:,0] = False
    w = weights*distractors/distractors.sum(1,keepdims=True)
    w[:,0] = weights[:,0]
    w *= len(games)/w.sum()
    use = w>0
    x, y = features[:,0][use], (~distractors)[use]
    scaler = StandardScaler().fit(x,sample_weight=w[use])
    model = LogisticRegression(C=.1,max_iter=500).fit(
        scaler.transform(x),y,sample_weight=w[use])
    return scaler,model


def measure(fit, features, valid, distances):
    scaler,model = fit
    logits = model.decision_function(scaler.transform(
        features.reshape(-1,features.shape[-1]))).reshape(valid.shape)
    score = np.where(valid, logits-PRIOR, -np.inf)
    # Require an improvement of at least one logit over leaving the click alone.
    score[:,:,0] += 1
    choice = score.argmax(axis=-1)
    error = np.take_along_axis(distances,choice[:,:,None],axis=-1)[:,:,0]
    before = distances[:,1,0]
    after = error[:,1]
    return dict(noisy_px=float(before.mean()), refined_px=float(after.mean()),
                noisy_hit=float((before<=10).mean()), refined_hit=float((after<=10).mean()),
                exact_harmed=float((error[:,0]>10).mean()),
                noisy_changed=float((choice[:,1]!=0).mean()))


def main():
    manifest, = INPUT.rglob('episodes.json')
    episodes = json.loads(manifest.read_text())
    games = sorted({e['game'] for e in episodes})
    expected = {(g,s,a) for g in games for s in (2027,2369) for a in ('v2','v6')}
    if (len(games)!=8 or len(episodes)!=32 or
            {(e['game'],e['seed'],e['arm']) for e in episodes}!=expected or
            any(e['error'] or e['seconds']!=600 for e in episodes)):
        raise RuntimeError('Expected the complete sustain comparison')
    rows = []
    for e in episodes:
        name = '{game}-{seed}-{arm}'.format(**e)
        rng = np.random.default_rng(e['seed']+10000*games.index(e['game'])+int(e['arm'][1:]))
        folder = manifest.parent/'episodes'/name
        rows.extend((e['game'],*r) for r in examples(folder,rng))
        print(name,len(rows),'total clicks',flush=True)
    groups, features, valid, distances = map(np.stack,zip(*rows))
    results = {}
    for game in games:
        test = groups==game
        if not test.any():
            continue
        fit = train(features[~test],valid[~test],groups[~test])
        metrics = measure(fit,features[test],valid[test],distances[test])
        results[game] = dict(clicks=int(test.sum()),**metrics)
        print(game,results[game],flush=True)
    macro = {k:float(np.mean([m[k] for m in results.values()])) for k in metrics}
    print('macro',macro,flush=True)
    report = dict(episodes=len(episodes),clicks=len(rows),games=results,
                  no_clicks=sorted(set(games)-results.keys()),macro=macro)
    (WORK/'refinement-report.json').write_text(json.dumps(report,indent=2)+'\n')
    scaler,model = train(features,valid,groups)
    weights = dict(mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),
                   coef=model.coef_[0].tolist(),intercept=float(model.intercept_[0]))
    (WORK/'refinement-weights.json').write_text(json.dumps(weights)+'\n')


if __name__=='__main__':
    main()
