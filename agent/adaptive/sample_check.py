"""Kaggle-only sample diagnostics. All four solvers match the saved Qwen submission."""
import time
from collections import Counter
import numpy as np
from solvers.dispatch import Agent as Dispatch
from gga.protocol import EpisodeEnded
from gga.game import Game

def check_game(player, name, seed):
    os.environ.update(GGA_SEED=str(seed))
    row = dict(game=name, seed=seed, minutes=10, rejected=0,
               times={}, first_point=None, error=None)
    game = Game(name)
    tools_used, latency = Counter(), []
    try:
        game.initialize({'minutes':10,'wall_s':2400})
        tools = game.tools()
        while not game.is_terminal():
            try:
                obs = game.get_observation()
            except EpisodeEnded:
                break
            if obs.info.get('remaining_s')==0:
                break
            started = time.monotonic()
            act = player.step(obs,tools)
            latency.append(time.monotonic()-started)
            if player.solver.__class__.__module__!='solvers.'+name:
                raise ValueError('Misdirected public sample')
            out = game.handle_tool(act.tool,act.params)
            if out.get('error')=='episode is stopped':
                break
            row['rejected'] += int(not out.get('ok'))
            tools_used[act.tool] += 1
            if row['first_point'] is None and (game.best_value or 0)>0:
                row['first_point'] = game.elapsed_s
            minute = int(obs.elapsed_s // 60)
            if minute and str(minute) not in row['times']:
                row['times'][str(minute)] = game.best_value
                print(name,'minute',minute,'best',game.best_value,flush=True)
    except Exception as exc:
        row['error'] = repr(exc)[:240]
    finally:
        game.stop()
    stats = game.render_stats or {}
    row.update(raw=game.best_value,score=game.get_score(),game_s=stats.get('game_s'),
               wall_s=stats.get('episode_wall_s'),relaunches=len(stats.get('relaunch_reasons',[])),
               actions=dict(tools_used),steps=len(latency),
               latency_p95=float(np.quantile(latency,.95)) if latency else None)
    if (game.driver_error or stats.get('observer_failures') or stats.get('reader_lost')
            or stats.get('input_timeouts') or stats.get('wall_capped_s') is not None
            or row['rejected'] or not latency or row['score'] is None
            or (row['game_s'] or 0)<599 or row['raw'] is None):
        row['error'] = row['error'] or 'Invalid episode'
    return row


def check_panel():
    rows = []
    player = Dispatch()
    for name in ('asteroid_capitalist','blarglike','off_line','cavebots'):
        row = check_game(player,name,6721)
        rows.append(row)
        print(json.dumps(row),flush=True)
        (WORK/'sample-scores.json').write_text(json.dumps(rows,indent=2))
    if any(row['error'] for row in rows):
        raise RuntimeError('Inspect the sample report for failed games')
    print('Public sample mean',np.mean([row['score'] for row in rows]),flush=True)


check_panel()
