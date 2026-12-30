"""Kaggle practice collection only. No practice modules enter the submission."""
from collections import Counter
import csv
from gga.game import Game
from gga.protocol import EpisodeEnded

if chromium.wait() != 0:
    raise RuntimeError('Browser setup failed. Inspect the Chromium install log.')
if not MANAGER.wait_until(SERVE_AT_S):
    raise RuntimeError('The model never became ready. Inspect serve.log before comparing policies.')

def play_practice(game_id, seed, arm):
    # One model server, no overlapping planner calls or episode memory.
    if BACKGROUND_COACH.current is not None:
        try:
            BACKGROUND_COACH.current.result(timeout=220)
        except Exception:
            if not BACKGROUND_COACH.available():
                raise RuntimeError('Planner still busy from previous episode')
    os.environ['GGA_SEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    wrapper, model_cls = PLAYERS[arm]
    player = wrapper(model_cls=model_cls)
    game = Game(game_id)
    floor = practice_games()[game_id]['scoring'].get('floor',0)
    delays, modes, rejected = [], Counter(), 0
    row = dict(game=game_id, seed=seed, arm=arm, seconds=SECONDS, raw=None,
               normalized=None, first_gain_s=None, first_model_s=None,
               opening_inputs=0, later_probes=0, error=None)
    prefix = f'{game_id}-{seed}-{arm}'
    dest = WORKING_DIR / 'episodes' / prefix
    dest.mkdir(parents=True, exist_ok=True)
    next_capture = 0
    trace = []
    try:
        game.initialize({'minutes': SECONDS/60, 'wall_s': SECONDS*2 + 70})
        tools = game.tools()
        while not game.is_terminal():
            try:
                obs = game.get_observation()
            except EpisodeEnded:
                break
            if obs.info.get('remaining_s') == 0:
                break
            if any(k in obs.info for k in ('game_id', 'genre', 'title')):
                raise RuntimeError('Practice metadata must be masked')
            started = time.monotonic()
            before = player.gemma.steps
            act = player.step(obs, tools)
            delay = time.monotonic()-started
            used_model = player.gemma.steps != before
            mode = player.gemma.mode if used_model else 'opening_or_keep'
            if used_model and row['first_model_s'] is None:
                row['first_model_s'] = obs.elapsed_s
            if not used_model and act.tool != 'skip':
                field = 'opening_inputs' if row['first_model_s'] is None else 'later_probes'
                row[field] += 1
            outcome = game.handle_tool(act.tool,act.params)
            if outcome.get('error') == 'episode is stopped':
                break
            modes[mode] += 1
            rejected += int(not outcome.get('ok'))
            delays.append(delay)
            # Proxy readings go to the recorder only. The agent sees no
            # environment score, game name, or privileged game state.
            value = game.best_value
            if value is not None and value > floor:
                if row['first_gain_s'] is None:
                    row['first_gain_s'] = game.elapsed_s
            filename = None
            if obs.elapsed_s >= next_capture:
                filename = f'{len(trace):05d}.jpg'
                (dest/filename).write_bytes(obs.image)
                next_capture = obs.elapsed_s + FRAME_SPACING
            trace.append(dict(seconds=obs.elapsed_s, frame=obs.frame, jpeg=filename,
                              mode=mode, tool=act.tool, params=act.params, ok=outcome.get('ok'),
                              applied_frame=outcome.get('frame'), latency_s=round(delay,4),
                              best_at_receipt=value))
    except Exception as exc:
        row['error'] = str(exc)[:240]
    finally:
        game.stop()
    stats = game.render_stats or {}
    row.update(raw=game.best_value, normalized=game.get_score(), decisions=len(delays),
               elapsed=stats.get('game_s'), rejected=rejected,
               p95_s=round(float(np.quantile(delays,0.95)),3) if delays else None,
               timeouts=sum(d>=90 for d in delays), modes=dict(modes),
               step_errors=getattr(player.gemma,'step_errors',0),
               events=dict(getattr(player.gemma,'events',{})))
    if (game.driver_error or stats.get('wall_capped_s') is not None or
            stats.get('reader_lost') or stats.get('observer_failures') or
            stats.get('input_timeouts') or not delays or not MANAGER.ready() or
            row['normalized'] is None or row['timeouts'] or row['rejected'] or row['step_errors'] or
            (stats.get('game_s') or 0) < SECONDS - 1):
        row['error'] = row['error'] or 'Incomplete episode, score reader, action or runtime error'
    # The pack can report a valid zero for a game that never starts, with
    # no raw reading. Keep that zero so failed starts are not discarded.
    with (dest/'steps.jsonl').open('w') as stream:
        for step in trace:
            stream.write(json.dumps(step)+'\n')
    (dest/'result.json').write_text(json.dumps(row, indent=2))
    return row


def collect():
    records = []
    for j,seed in enumerate(SEEDS):
        for i,game_id in enumerate(GAME_IDS):
            arms = tuple(PLAYERS)
            if (i+j)%2:
                arms = arms[::-1]
            for arm in arms:
                row = play_practice(game_id, seed, arm)
                records.append(row)
                print(f"{game_id:20} {seed} {arm}  best={row['raw']}  "
                      f"score={row['normalized']}  first_model_s={row['first_model_s']}  "
                      f"probes={row['opening_inputs']}+{row['later_probes']}  "
                      f"p95={row['p95_s']}  error={row['error']}",flush=True)
                (WORKING_DIR/'episodes.json').write_text(json.dumps(records,indent=2))
            if all(r['error'] for r in records[-2:]) and len(records)>=4 and all(
                    r['error'] for r in records[-4:]):
                raise RuntimeError('Two consecutive pairs failed. Inspect episodes.json before retrying.')
    return records

records = collect()
