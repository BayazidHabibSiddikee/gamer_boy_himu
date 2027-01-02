"""Pair only successful, fully observed episodes, one vote per game."""
import csv
import json
import statistics


def outcomes(values):
    return dict(wins=sum(d > 0 for d in values), ties=values.count(0),
                losses=sum(d < 0 for d in values))


def report_gym(records, arms, games, seeds, seconds, work):
    baseline, challenger = arms
    index = {(r['game'], r['seed'], r['arm']): r for r in records}
    wanted = {(game, seed, arm) for game in games for seed in seeds for arm in arms}
    if set(index) != wanted or len(index) != len(records):
        raise ValueError('Missing, duplicate or unexpected episodes')
    pairs = []
    for game in games:
        for seed in seeds:
            a, b = [index[game, seed, arm] for arm in arms]
            problem = a['error'] or b['error']
            pair = dict(game=game, seed=seed, error=problem)
            for r in (a,b):
                for key in ('raw', 'normalized', 'first_model_s', 'first_gain_s', 'opening_inputs',
                            'later_probes', 'replies', 'failed_calls', 'p95_s'):
                    pair[r['arm']+'_'+key] = r[key]
            for field in ('raw', 'normalized'):
                pair[field+'_delta'] = (b[field]-a[field] if not problem and
                                        None not in (a[field], b[field]) else None)
            pairs.append(pair)
    with (work/'paired.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)
    result = dict(control=baseline, candidate=challenger, seconds=seconds,
                  seeds=seeds, games=games, pairs=len(pairs), opening={})
    valid = {(p['game'],p['seed']) for p in pairs if not p['error']}
    for arm in arms:
        group = [r for r in records if r['arm']==arm and (r['game'],r['seed']) in valid]
        times = [r['first_model_s'] for r in group if r['first_model_s'] is not None]
        result['opening'][arm] = dict(
            valid=len(group), never_handed_over=len(group)-len(times),
            median_handoff_s=statistics.median(times) if times else None,
            positive=sum(r['first_gain_s'] is not None for r in group),
            **{key:sum(r[key] for r in group) for key in
               ('opening_inputs','later_probes','replies','failed_calls')})
    for field in ('raw', 'normalized'):
        metric = field+'_delta'
        values = [p[metric] for p in pairs if p[metric] is not None]
        per_game = {}
        for name in games:
            diffs = [p[metric] for p in pairs if p['game']==name]
            if None not in diffs:
                per_game[name] = statistics.mean(diffs)
        item = dict(complete=len(values)==len(pairs), scored=len(values),
                    pairs=outcomes(values), games=outcomes(list(per_game.values())),
                    per_game_delta=per_game)
        if field=='normalized' and item['complete']:
            item['mean_delta'] = statistics.mean(values)
            item['mean_by_arm'] = {arm:statistics.mean(p[arm+'_normalized'] for p in pairs)
                                   for arm in arms}
            item['by_seed'] = {seed:statistics.mean(p[metric] for p in pairs if p['seed']==seed)
                               for seed in seeds}
        result[field] = item
    (work/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    return result
