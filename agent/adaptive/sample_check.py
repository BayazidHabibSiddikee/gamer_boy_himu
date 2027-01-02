"""Private Kaggle diagnostics. Inspect the visible displays of the four published games."""
import time
from collections import Counter
import numpy as np
from solvers.dispatch import Agent as Dispatch
from gga.protocol import EpisodeEnded
from gga.game import Game


def check_game(player, name, seed):
    os.environ.update(GGA_SEED=str(seed))
    row = dict(game=name,seed=seed,seconds=SECONDS,rejected=0,error=None)
    game = Game(name)
    tools_used, latency, captures = Counter(), [], []
    folder = WORK/'frames'/name
    folder.mkdir(parents=True,exist_ok=True)
    next_time, last, longest = 0., None, 0.
    try:
        game.initialize({'minutes':SECONDS/60,'wall_s':4*SECONDS+120})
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
            now = obs.elapsed_s
            if name=='cavebots' and player.solver.battle_since is not None:
                longest = max(longest,now-player.solver.battle_since)
            if now>=next_time:
                path = folder/f'{obs.frame:06d}.jpg'
                path.write_bytes(obs.image)
                captures.append(dict(seconds=now,file=path.name))
                next_time += CAPTURE_EVERY
                if len(captures)%6==1:
                    print(name,now,'game seconds',len(captures),'screen captures',flush=True)
            last = obs
    except Exception as exc:
        row['error'] = repr(exc)[:240]
    finally:
        game.stop()
    if last is not None:
        (folder/'final.jpg').write_bytes(last.image)
    stats = game.render_stats or {}
    row.update(game_s=stats.get('game_s'),wall_s=stats.get('episode_wall_s'),
               relaunches=len(stats.get('relaunch_reasons',[])),
               actions=dict(tools_used),steps=len(latency),frames=captures,
               latency_p95=float(np.quantile(latency,.95)) if latency else None)
    if name=='cavebots':
        row['longest_visible_battle_s'] = round(longest,2)
    if (game.driver_error or stats.get('input_timeouts') or stats.get('wall_capped_s') is not None
            or row['rejected'] or not latency or (row['game_s'] or 0)<SECONDS-1 or not captures):
        row['error'] = row['error'] or 'Invalid episode'
    return row


def check_panel():
    rows = []
    player = Dispatch()
    for name in ('asteroid_capitalist','blarglike','off_line','cavebots'):
        row = check_game(player,name,6721)
        rows.append(row)
        print(json.dumps({k:v for k,v in row.items() if k!='frames'}),flush=True)
        (WORK/'sample-trace.json').write_text(json.dumps(rows,indent=2))
    if any(row['error'] for row in rows):
        raise RuntimeError('Inspect the sample report for failed games')


check_panel()
