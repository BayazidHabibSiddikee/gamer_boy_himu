"""Check the 23 reserved Open Jam games on Kaggle CPU, independent of model play.

Uses the readers and random input policy from Alex Chilton's Open Jam pack.
No scores or privileged game state go to either player.
"""
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path('/kaggle/input')
WORK = Path('/kaggle/working')
if not ROOT.is_dir() or not WORK.is_dir() or os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
    raise SystemExit('Use a private Kaggle calibration notebook.')

manifest, = ROOT.rglob('data/extra_games/games_extra.json')
pack = manifest.parents[2]
harness_file, = ROOT.rglob('gga/protocol.py')
harness = harness_file.parents[1]
wheels, = ROOT.rglob('kit/wheels')
kit = wheels.parent
scratch = tempfile.TemporaryDirectory(prefix='open-jam-')
browser = Path(scratch.name)/'browsers'
shutil.copytree(kit/'browsers',browser)
subprocess.run(['chmod','-R','u+x',str(browser)],check=True)
subprocess.run(['dpkg','-i',*map(str,sorted((kit/'debs').glob('*.deb')))],
               check=True,stdout=subprocess.DEVNULL)
subprocess.run([sys.executable,'-m','pip','install','-q','--no-index',
                '--find-links',str(wheels),'playwright'],check=True)
os.environ.update(PLAYWRIGHT_BROWSERS_PATH=str(browser), GGA_HEADLESS='1',
                  GGA_ROOT=str(harness), GGA_RANDOM_SEED='0', GGA_SEED='5101')
sys.path[:0] = [str(pack/'tools'),str(harness)]
import extra_games  # registers the dataset's readers with the competition harness
from gga.game import Game
from gga.protocol import Action, EpisodeEnded
from random_key_agent import Agent as RandomPlayer

registry = json.loads(manifest.read_text())['games']
games = sorted(name for name,game in registry.items()
               if game.get('scoring') and not game.get('trivial')
               and name not in ('off_line','radius_raid'))
if len(games)!=23 or any(registry[g].get('published') for g in games):
    raise ValueError('Unexpected Open Jam reserve panel')
# V1 exhausted its wall budget on three titles and found two additional
# menu-only idle runs. Recheck both policies on just these five titles.
RECHECK = ('captain_katamov','sopwith_back','lazer_car','lovely_drive','rainbow_dash')
if not set(RECHECK).issubset(games):
    raise ValueError('Unexpected Open Jam recheck panel')
print('Rechecking',RECHECK,flush=True)


def collect(name, policy):
    row = dict(game=name,policy=policy,raw=None,steps=0,rejected=0,error=None)
    player = RandomPlayer() if policy=='random' else None
    game = None
    try:
        game = Game(name)
        if game.reader is None:
            raise ValueError('No registered reader')
        game.initialize({'minutes':2,'wall_s':1200})
        tools = game.tools()
        while not game.is_terminal():
            try:
                obs = game.get_observation()
            except EpisodeEnded:
                break
            if obs.info.get('remaining_s')==0:
                break
            if any(key in obs.info for key in ('game_id','title','genre')):
                raise ValueError('Game identity was exposed')
            action = player.step(obs,tools) if player else Action('skip')
            result = game.handle_tool(action.tool,action.params)
            if result.get('error')=='episode is stopped':
                break
            row['steps'] += 1
            row['rejected'] += int(not result.get('ok'))
    except Exception as exc:
        row['error'] = repr(exc)[:240]
    finally:
        if game is not None:
            try:
                game.stop()
                stats = game.render_stats or {}
                row.update(raw=game.best_value,normalized=game.get_score(),elapsed=stats.get('game_s'),
                           wall=stats.get('episode_wall_s'),states=stats.get('state_s'),
                           wall_capped_s=stats.get('wall_capped_s'),
                           relaunches=len(stats.get('relaunch_reasons',[])))
                states = row['states'] or {}
                menu = (row['raw'] is None and row['normalized']==0 and states.get('menu',0)>0
                        and set(states)<={'menu','loading','setup'})
                if (game.driver_error or stats.get('observer_failures') or stats.get('reader_lost')
                        or stats.get('input_timeouts') or stats.get('wall_capped_s') is not None
                        or (row['elapsed'] or 0)<119 or row['rejected'] or not row['steps']
                        or row['normalized'] is None or not math.isfinite(row['normalized'])
                        or (not menu and (row['raw'] is None or not math.isfinite(row['raw'])))):
                    row['error'] = row['error'] or 'Incomplete play, invalid input or missing score'
                row['reading'] = 'error' if row['error'] else 'menu_only' if menu else 'scored'
            except Exception as exc:
                row['error'] = row['error'] or repr(exc)[:240]
    print(json.dumps(row),flush=True)
    return row


def compare(name):
    idle,active = [collect(name,mode) for mode in ('idle','random')]
    attempts = [idle,active]
    scale = registry[name]['scoring']
    completed = not (idle['error'] or active['error'])
    valid = completed and idle['raw'] is not None and active['raw'] is not None
    result = dict(game=name,completed=completed,valid=valid,attempts=attempts,
                  idle=idle['raw'],random=active['raw'],
                  pack_idle=scale['idle'],reference=scale['reference'],
                  reference_policy=registry[name]['calibration']['best_by'])
    if completed:
        result['normalized_delta'] = active['normalized']-idle['normalized']
    if valid:
        result.update(delta=active['raw']-idle['raw'], idle_changed=idle['raw']!=scale['idle'])
    return result


rows = []
for name in RECHECK:
    rows.append(compare(name))
    (WORK/'recheck.json').write_text(json.dumps(rows,indent=2)+'\n')
    print('Finished',len(rows),'of',len(RECHECK),name,rows[-1].get('delta'),flush=True)
usable = [r for r in rows if r['valid']]
print('Complete pairs',sum(r['completed'] for r in rows),'both raw',len(usable),
      'positive',sum(r['delta']>0 for r in usable),
      'idle drift',sum(r['idle_changed'] for r in usable),flush=True)
