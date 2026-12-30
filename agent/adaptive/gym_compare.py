from statistics import median

games = ('bullet_storm', 'vector_rocks', 'falling_blocks', 'brick_breaker',
         'paddle_duel', 'fair_mines', 'bubble_merge', 'sunset_racer')
seeds = (2741, 3187)
seconds = 20


def play(name, seed, arm):
    os.environ.update(GYM_GAME=name, GGA_SEED=str(seed), GGA_RANDOM_SEED=str(seed))
    random.seed(seed)
    np.random.seed(seed)
    wrapper = Agent if arm == 'v6' else QuickStartAgent
    player = wrapper(model_cls=GymPlayer)
    game = Game(name)
    row = dict(game=name, seed=seed, arm=arm, handoff=None, opening=0, later=0,
               first_positive=None, rejected=0, steps=0, error=None)
    try:
        game.initialize({'minutes':seconds/60, 'wall_s':120})
        tools = game.tools()
        while not game.is_terminal():
            try:
                obs = game.get_observation()
            except EpisodeEnded:
                break
            if obs.info.get('remaining_s') == 0:
                break
            before = player.gemma.steps
            action = player.step(obs, tools)
            outcome = game.handle_tool(action.tool,action.params)
            if outcome.get('error') == 'episode is stopped':
                break
            row['steps'] += 1
            row['rejected'] += int(not outcome.get('ok'))
            if player.gemma.steps != before:
                if row['handoff'] is None:
                    row['handoff'] = obs.elapsed_s
            elif action.tool != 'skip':
                row['opening' if row['handoff'] is None else 'later'] += 1
            if row['first_positive'] is None and (game.best_value or 0) > 0:
                row['first_positive'] = game.elapsed_s
    except Exception as exc:
        row['error'] = repr(exc)[:300]
    finally:
        game.stop()
    stats = game.render_stats or {}
    row.update(raw=game.best_value, elapsed=stats.get('game_s'))
    if (game.driver_error or stats.get('observer_failures') or stats.get('reader_lost')
            or stats.get('input_timeouts') or stats.get('wall_capped_s') is not None
            or (row['elapsed'] or 0)<seconds-1 or row['rejected'] or not row['steps']):
        row['error'] = row['error'] or 'Incomplete game, reader or input failure'
    return row


rows, pairs = [], []
for j, seed in enumerate(seeds):
    for i, name in enumerate(games):
        outcomes = {}
        for arm in (('v6','v3') if (i+j)%2==0 else ('v3','v6')):
            row = outcomes[arm] = play(name,seed,arm)
            rows.append(row)
            print(json.dumps(row),flush=True)
            (work/'episodes.json').write_text(json.dumps(rows,indent=2))
        a,b = outcomes['v6'],outcomes['v3']
        valid = not (a['error'] or b['error'])
        # Preserve missing readings separately. Raw units differ by game.
        comparable = valid and a['raw'] is not None and b['raw'] is not None
        delta = b['raw']-a['raw'] if comparable else None
        pairs.append(dict(game=name,seed=seed,valid=valid,v6=a['raw'],v3=b['raw'],delta=delta))
        if len(pairs)>=2 and not any(p['valid'] for p in pairs[-2:]):
            raise RuntimeError('Two failed pairs. Inspect episodes.json.')

values = [p['delta'] for p in pairs if p['delta'] is not None]
report = dict(pairs=pairs,valid=sum(p['valid'] for p in pairs),scored=len(values),
              wins=sum(v>0 for v in values),ties=values.count(0),losses=sum(v<0 for v in values))
valid_ids = {(p['game'],p['seed']) for p in pairs if p['valid']}
for arm in ('v6','v3'):
    group = [r for r in rows if r['arm']==arm and (r['game'],r['seed']) in valid_ids]
    times = [r['handoff'] for r in group if r['handoff'] is not None]
    report[arm] = dict(median_handoff=median(times) if times else None,
                       no_handoff=len(group)-len(times),opening=sum(r['opening'] for r in group),
                       later=sum(r['later'] for r in group),
                       positive=sum(r['first_positive'] is not None for r in group))
print(json.dumps(report),flush=True)
(work/'summary.json').write_text(json.dumps(report,indent=2))
