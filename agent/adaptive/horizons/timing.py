"""Audit time to progress and reversals in the 32 recorded sustain episodes."""
import json
from math import isclose
from pathlib import Path
from statistics import mean, median

CUTS = (75, 150, 300, 450, 600)
# Raw points per normalized unit in these particular practice recordings.
# Require the transformation to reproduce every full score before using it.
SCALE = {'g2048':8000, 'zero_volt_x':20000, 'bounce_back':4000, 'canvas_td':500,
         'a_dark_room':300, 'progress_knight':400, 'klondike':52, 'pulsegrid':600000}


def episode(root, rec):
    name = '{game}-{seed}-{arm}'.format(**rec)
    scale = SCALE[rec['game']]
    # An unstarted game can have a valid zero normalized score without
    # any raw reading. Keep it as a zero and label it explicitly.
    final = 0 if rec['raw'] is None else rec['raw']
    if (rec['seconds']!=600 or rec['error'] or rec['rejected'] or
            not isclose(min(1,final/scale),rec['normalized'],abs_tol=1e-8)):
        raise ValueError(f'Unexpected score or incomplete episode in {name}')
    with (root/'episodes'/name/'steps.jsonl').open() as f:
        rows = [json.loads(line) for line in f]
    if len(rows)!=rec['decisions'] or any(b['seconds']<=a['seconds'] for a,b in zip(rows,rows[1:])):
        raise ValueError(f'Invalid trace for {name}')
    # Best value is logged when the call returns, potentially much later
    # than the observation. Use the next observation as a conservative
    # upper bound on when that reading becomes available.
    readings = [(b['seconds'],a['best_at_receipt']) for a,b in zip(rows,rows[1:])
                if a['best_at_receipt'] is not None]
    readings.append((600,final))
    if any(b<a for (_,a),(_,b) in zip(readings,readings[1:])):
        raise ValueError(f'Best score decreased in {name}')
    points = []
    for cutoff in CUTS:
        at, raw = next(((t,v) for t,v in reversed(readings) if t<=cutoff),(None,0))
        points.append(dict(raw=raw, score=min(1,raw/scale),
                           lag_s=round(cutoff-at,2) if at is not None else None))
    handoff = next((r['seconds'] for r in rows if r['mode']!='opening_or_keep'),None)
    later = [r['seconds'] for r in rows if r['mode']=='opening_or_keep' and
             handoff is not None and r['seconds']>handoff and r['tool']!='skip']
    return dict(points=points, handoff=handoff, later=len(later),
                after_75=sum(t>75 for t in later), last_probe=max(later,default=None),
                missing_raw=rec['raw'] is None,
                reached_final_s=next(t for t,v in readings if v==final) if final else None)


def sign(x):
    return (x>0)-(x<0)


def audit_timing(manifest, output, arms, seeds):
    control, candidate = arms
    rows = json.loads(manifest.read_text())
    ids = {(r['game'],r['seed'],r['arm']) for r in rows}
    if len(rows)!=32 or ids!={(g,s,a) for g in SCALE for s in seeds for a in arms}:
        raise ValueError('Expected both policies and seeds on each sustain game')
    data = {(r['game'],r['seed'],r['arm']):episode(manifest.parent,r) for r in rows}
    pairs = []
    for g in SCALE:
        for s in seeds:
            a,b = (data[g,s,arm] for arm in arms)
            delta = [y['score']-x['score'] for x,y in zip(a['points'],b['points'])]
            pairs.append(dict(game=g,seed=s,delta=delta))
    stats = []
    for i,cut in enumerate(CUTS):
        deltas = [p['delta'][i] for p in pairs]
        outcomes = [sign(d)*sign(p['delta'][-1]) for d,p in zip(deltas,pairs)]
        read = [r['points'][i] for r in data.values()]
        lags = [r['lag_s'] for r in read if r['lag_s'] is not None]
        stats.append(dict(seconds=cut, mean_delta=mean(deltas),
                          ahead=sum(d>0 for d in deltas),tied=deltas.count(0),
                          behind=sum(d<0 for d in deltas),same_winner=outcomes.count(1),
                          reversed=outcomes.count(-1),either_tied=outcomes.count(0),
                          unobserved=len(read)-len(lags),largest_lag_s=max(lags,default=None),
                          still_improves=sum(r['points'][i]['score']<r['points'][-1]['score']
                                             for r in data.values())))
        print(stats[-1],flush=True)
    probes = {}
    for arm in arms:
        group = [r for (_,_,a),r in data.items() if a==arm]
        times = [r['reached_final_s'] for r in group if r['reached_final_s'] is not None]
        probes[arm] = dict(later_inputs=sum(r['later'] for r in group),
                           inputs_after_75=sum(r['after_75'] for r in group),
                           episodes_after_75=sum(r['after_75']>0 for r in group),
                           positive=len(times), median_final_s=median(times) if times else None)
    print(probes,flush=True)
    result = dict(control=control,candidate=candidate,seconds=CUTS,stats=stats,probes=probes,pairs=pairs,
                  episodes={f'{g}-{s}-{a}':r for (g,s,a),r in data.items()})
    (output/'timing.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    manifest, = Path('/kaggle/input').rglob('episodes.json')
    audit_timing(manifest, Path('/kaggle/working'), ('v6','v2'), (2027,2369))
