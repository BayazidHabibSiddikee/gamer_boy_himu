"""Paired report, one vote per game regardless of the number of turns."""
by_id = {(r['game'],r['seed'],r['arm']):r for r in records}
pairs = []
for title in GAME_IDS:
    for seed in SEEDS:
        a,b = (by_id[title,seed,k] for k in ('v6','v2'))
        valid = not (a['error'] or b['error'])
        pairs.append(dict(game=title, seed=seed, v6_raw=a['raw'], v2_raw=b['raw'],
                          v6=a['normalized'], v2=b['normalized'],
                          delta=b['normalized']-a['normalized'] if valid else None,
                          v6_p95=a['p95_s'], v2_p95=b['p95_s'],
                          error=a['error'] or b['error']))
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
    per_game[name] = round(float(np.mean(values)),6)
    print(f'{name:22} {per_game[name]:+.4f}  {values}')
complete = len(per_game)==len(GAME_IDS)
summary = dict(complete=complete, seconds=SECONDS, seeds=SEEDS,
               games=GAME_IDS, per_game_delta=per_game, pairs=len(pairs))
if complete:
    gains = list(per_game.values())
    seed_delta = [np.mean([p['delta'] for p in pairs if p['seed']==s]) for s in SEEDS]
    # Even if one outlier is removed, does the direction of the gain survive?
    robust = len(gains)>1 and sum(gains)-max(gains)>0
    advance = (len(SEEDS)>=2 and len(gains)>=6 and min(seed_delta)>0 and robust
               and np.mean(gains)>=0.02 and min(gains)>-0.15)
    summary.update(mean_delta=float(np.mean(gains)), seed_deltas=list(map(float,seed_delta)),
                   recommendation='Run on untouched games' if advance else 'Keep V6 for now')
else:
    summary['recommendation'] = 'Review errors before comparing'
print(json.dumps(summary,indent=2))
(WORKING_DIR/'summary.json').write_text(json.dumps(summary,indent=2))
