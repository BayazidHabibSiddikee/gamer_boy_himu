"""Count raw wins within each game. Reference agents can be very weak."""
from statistics import mean

baseline, challenger = PLAYERS
index = {(r['game'],r['seed'],r['arm']):r for r in records}
expected = {(g,s,a) for g in GAME_IDS for s in SEEDS for a in PLAYERS}
if set(index)!=expected or len(records)!=len(expected):
    raise ValueError('Missing, duplicate or unexpected episode')


def outcome(delta):
    return 'missing' if delta is None else 'win' if delta>0 else 'loss' if delta<0 else 'tie'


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


pairs = []
for game_id in GAME_IDS:
    scale = jam_games[game_id]['scoring']
    for seed in SEEDS:
        a, b = (index[game_id,seed,arm] for arm in PLAYERS)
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


def tally(outcomes):
    counts = Counter(outcomes)
    return {k:counts[k] for k in ('win','tie','loss','missing')}


by_game = {}
for name in GAME_IDS:
    values = [p['raw_delta'] for p in pairs if p['game']==name]
    by_game[name] = outcome(None if None in values else mean(values))
complete = 'missing' not in by_game.values()
normalized_complete = all(p['normalized_delta'] is not None for p in pairs)
summary = dict(control=baseline, candidate=challenger, seconds=SECONDS, seeds=SEEDS,
               complete=complete, games=by_game, game_results=tally(by_game.values()),
               pair_results=tally(p['result'] for p in pairs),
               per_seed={s:tally(p['result'] for p in pairs if p['seed']==s) for s in SEEDS},
               readings={a:dict(Counter(p[a+'_reading'] for p in pairs)) for a in PLAYERS},
               normalized_complete=normalized_complete,
               normalized_delta=mean(p['normalized_delta'] for p in pairs) if normalized_complete else None,
               raw_differences_hidden_by_clipping=sum(
                   p['normalized_delta']==0 and p['raw_delta'] not in (None,0) for p in pairs))
with (WORKING_DIR/'paired.csv').open('w',newline='') as f:
    out = csv.DictWriter(f,fieldnames=list(pairs[0]))
    out.writeheader()
    out.writerows(pairs)
(WORKING_DIR/'summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
if not normalized_complete:
    print('Resolve failed or unexplained readings before drawing conclusions.')
elif not complete:
    print('Menu-only runs have a normalized zero and no raw comparison. See paired.csv.')
