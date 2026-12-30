"""Count raw wins within each game. Reference agents can be very weak."""
from collections import Counter
import csv
import json
from statistics import mean


def outcome(delta):
    if delta is None:
        return 'missing'
    if delta == 0:
        return 'tie'
    return 'win' if delta > 0 else 'loss'


def reading(row):
    if row['error'] or row['normalized'] is None:
        return 'error'
    if row['raw'] is not None:
        return 'scored'
    # The harness can return a valid normalized zero without a raw best.
    # Require actual menu time and no evidence of play or reader loss.
    states = row['states']
    if (row['normalized']==0 and states.get('menu',0)>0
            and set(states) <= {'menu','loading','setup'}):
        return 'menu_only'
    return 'missing'


def tally(outcomes):
    counts = Counter(outcomes)
    return {k:counts[k] for k in ('win','tie','loss','missing')}


def write_jam_report(records, players, games, seeds, seconds, scales, output):
    baseline, challenger = players
    index = {(r['game'],r['seed'],r['arm']):r for r in records}
    expected = {(g,s,a) for g in games for s in seeds for a in players}
    if set(index)!=expected or len(records)!=len(expected):
        raise ValueError('Missing, duplicate or unexpected episode')
    if any(r['seconds'] != seconds for r in records):
        raise ValueError('Mismatched episode duration')
    pairs = []
    for game_id in games:
        scale = scales[game_id]
        for seed in seeds:
            a, b = (index[game_id,seed,arm] for arm in players)
            error = a['error'] or b['error']
            status = (reading(a),reading(b))
            if not error and any(s in ('error','missing') for s in status):
                error = 'Unexplained missing score'
            delta = b['raw']-a['raw'] if status==('scored','scored') else None
            pair = dict(game=game_id,seed=seed,idle=scale['idle'],reference=scale['reference'],
                        error=error,raw_delta=delta,result=outcome(delta),
                        normalized_delta=b['normalized']-a['normalized'] if not error else None)
            for arm, record in ((baseline,a),(challenger,b)):
                pair[arm+'_reading'] = reading(record)
                pair[arm+'_menu_s'] = record['states'].get('menu',0)
                for field in ('raw','normalized','first_gain_s','first_model_s',
                              'opening_inputs','later_probes','p95_s'):
                    pair[arm+'_'+field] = record[field]
            pairs.append(pair)

    by_game = {}
    for name in games:
        values = [p['raw_delta'] for p in pairs if p['game']==name]
        by_game[name] = outcome(None if None in values else mean(values))
    complete = 'missing' not in by_game.values()
    normalized_complete = all(p['normalized_delta'] is not None for p in pairs)
    summary = dict(control=baseline, candidate=challenger, seconds=seconds, seeds=seeds,
                   complete=complete, both_seeds=set(seeds)=={5501,5801},
                   games=by_game, game_results=tally(by_game.values()),
                   pair_results=tally(p['result'] for p in pairs),
                   per_seed={s:tally(p['result'] for p in pairs if p['seed']==s) for s in seeds},
                   readings={a:dict(Counter(p[a+'_reading'] for p in pairs)) for a in players},
                   normalized_complete=normalized_complete,
                   normalized_delta=mean(p['normalized_delta'] for p in pairs) if normalized_complete else None,
                   raw_differences_hidden_by_clipping=sum(
                       p['normalized_delta']==0 and p['raw_delta'] not in (None,0) for p in pairs))
    with (output/'paired.csv').open('w',newline='') as f:
        out = csv.DictWriter(f,fieldnames=list(pairs[0]))
        out.writeheader()
        out.writerows(pairs)
    (output/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
    if not normalized_complete:
        print('Resolve failed or unexplained readings before drawing conclusions.')
    elif not complete:
        print('Menu-only runs have a normalized zero and no raw comparison. See paired.csv.')
    return summary
