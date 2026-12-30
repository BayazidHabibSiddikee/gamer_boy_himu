"""Paired report, one vote per game regardless of the number of turns."""
by_id = {(r['game'],r['seed'],r['arm']):r for r in records}
control, candidate = PLAYERS
expected = {(game, seed, arm) for game in GAME_IDS for seed in SEEDS for arm in PLAYERS}
if set(by_id) != expected or len(records) != len(expected):
    raise ValueError('Missing, duplicate or unexpected episodes in paired results')
pairs = []
for title in GAME_IDS:
    for seed in SEEDS:
        a,b = (by_id[title,seed,k] for k in PLAYERS)
        valid = not (a['error'] or b['error'])
        pair = dict(game=title, seed=seed)
        for arm, row in ((control, a), (candidate, b)):
            pair[arm] = row['normalized']
            pair[arm + '_p95'] = row['p95_s']
            for field in ('raw', 'first_model_s', 'first_gain_s', 'opening_inputs', 'later_probes'):
                pair[arm + '_' + field] = row[field]
        pair.update(delta=b['normalized']-a['normalized'] if valid else None,
                    error=a['error'] or b['error'])
        pairs.append(pair)
with (WORKING_DIR/'paired.csv').open('w', newline='') as stream:
    writer = csv.DictWriter(stream,fieldnames=list(pairs[0]))
    writer.writeheader()
    writer.writerows(pairs)
print('Practice scores only. Higher is better. The references are provisional.')
per_game = {}
for name in GAME_IDS:
    values = [p['delta'] for p in pairs if p['game']==name]
    if None in values:
        print(f'{name:22} incomplete')
        continue
    per_game[name] = float(np.mean(values))
    print(f'{name:22} {per_game[name]:+.4f}  {values}')
complete = len(per_game)==len(GAME_IDS)
summary = dict(complete=complete, control=control, candidate=candidate, seconds=SECONDS, seeds=SEEDS,
               games=GAME_IDS, per_game_delta=per_game, pairs=len(pairs))
summary['opening'] = {}
for arm in PLAYERS:
    rows = [r for r in records if r['arm']==arm and not r['error']]
    times = [r['first_model_s'] for r in rows if r['first_model_s'] is not None]
    summary['opening'][arm] = dict(
        valid=len(rows), never_handed_over=len(rows)-len(times),
        median_handoff_s=float(np.median(times)) if times else None,
        initial_inputs=sum(r['opening_inputs'] for r in rows),
        later_probes=sum(r['later_probes'] for r in rows),
        episodes_with_gain=sum(r['first_gain_s'] is not None for r in rows))
if complete:
    summary['mean_score'] = {arm: float(np.mean([p[arm] for p in pairs])) for arm in PLAYERS}
    summary['pair_outcomes'] = dict(
        wins=sum(p['delta'] > 0 for p in pairs),
        ties=sum(p['delta'] == 0 for p in pairs),
        losses=sum(p['delta'] < 0 for p in pairs))
    gains = list(per_game.values())
    seed_delta = [np.mean([p['delta'] for p in pairs if p['seed']==s]) for s in SEEDS]
    # Even if one outlier is removed, does the direction of the gain survive?
    robust = len(gains)>1 and sum(gains)-max(gains)>0
    advance = (len(SEEDS)>=2 and len(gains)>=6 and min(seed_delta)>0 and robust
               and np.mean(gains)>=0.02 and min(gains)>-0.15)
    summary.update(mean_delta=float(np.mean(gains)), seed_deltas=list(map(float,seed_delta)),
                   recommendation='Run on untouched games' if advance else 'Keep '+control.upper()+' for now')
else:
    summary['recommendation'] = 'Review errors before comparing'
print(json.dumps(summary,indent=2))
(WORKING_DIR/'summary.json').write_text(json.dumps(summary,indent=2))
