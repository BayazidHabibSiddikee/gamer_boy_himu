"""Assemble private Qwen comparisons from the tracked competition agent and collector."""
import json
from build import HERE, change, check_globals, code, md

GAMES = ('bullet_storm', 'vector_rocks', 'falling_blocks', 'brick_breaker',
         'paddle_duel', 'fair_mines', 'bubble_merge', 'sunset_racer')

COUNTERS = """
# Count actual completed inference calls, separately from wrapper decisions.
# Each pair starts only after the previous agent's planner has finished.
_model_generate = MANAGER.generate
calls = Counter()


def measured_generate(*args, **kwargs):
    try:
        answer = _model_generate(*args, **kwargs)
    except Exception:
        calls['failed'] += 1
        raise
    calls['replies' if answer else 'empty'] += 1
    return answer


MANAGER.generate = measured_generate
"""


def gym_collector():
    src = (HERE/'practice.py').read_text()
    src = change(src, 'from gga.game import Game', COUNTERS)
    src = change(src, "    os.environ['GGA_SEED'] = str(seed)", """    calls.clear()
    os.environ.update(GGA_SEED=str(seed), GGA_RANDOM_SEED=str(seed))""")
    src = change(src, "            if any(k in obs.info", """            for field in ('game_id','genre','title'):
                obs.info.pop(field, None)
            if any(k in obs.info""")
    src = change(src, 'best_at_receipt=value', """held=obs.held, program_left_s=obs.program_left_s,
                              best_at_receipt=value""")
    src = change(src, '    stats = game.render_stats or {}', """    pending = BACKGROUND_COACH.current
    if pending is not None:
        try:
            pending.result(timeout=220)
        except Exception as exc:
            row['error'] = row['error'] or f'Planner error {type(exc).__name__}'
    row.update(replies=calls['replies'], failed_calls=calls['failed'], empty_calls=calls['empty'])
    if row['first_model_s'] is not None and not row['replies']:
        row['error'] = row['error'] or 'No completed inference calls after handoff'
    stats = game.render_stats or {}""")
    src = change(src, 'f"p95=', '''f"replies={row['replies']} failed_calls={row['failed_calls']}  "
                      f"p95=''')
    return src


def build():
    template = HERE/'quick_sustain'
    meta = json.loads((template/'kernel-metadata.json').read_text())
    book = json.loads((template/meta['code_file']).read_text())
    cells = book['cells']
    origin = ''.join(cells[0]['source']).split('## Origin and changes')[1]
    cells[0] = md("""# Qwen Game Gym V1

Compare the V6 and Quick Start V3 competition wrappers with the **same Qwen model** on
[Game Gym](https://www.kaggle.com/datasets/abishek9324/gga-game-gym). No scripted player is loaded.
Each game gets two seeds and both play orders. The browser uses the requested seed.
Generation and timing may vary. This private development run takes 64 game minutes plus startup and browser overhead.

The recorder keeps the scores and game identifiers out of the player's observations.
Use raw points within a game. Normalized scores are secondary and rely on provisional bot references.
Keep the recordings private. This comparison cannot submit an entry.

## Origin and changes"""+origin)
    cells[2] = code(f"GAME_IDS = {GAMES!r}\nSEEDS = (6407, 6551)\nSECONDS = 120\nFRAME_SPACING = 2.0\n")
    cells[5] = code((HERE/'gym_install.py').read_text())
    cells[23] = code(gym_collector())
    cells[24:28] = [
        md('## Results by game and seed\n\nMissing readings stay unresolved. Check the reply count for each player.'),
        code((HERE/'gym_report.py').read_text()+
             '\nprint(json.dumps(report_gym(records, tuple(PLAYERS), GAME_IDS, SEEDS, SECONDS, WORKING_DIR), indent=2))\n')]
    check_globals(cells)
    meta.update(id='bayazidhs/gga-qwen-game-gym-v1', title='GGA Qwen Game Gym V1',
                code_file='gga-qwen-game-gym-v1.ipynb',
                dataset_sources=['dfranzen/pennyroyal-v253','abishek9324/gga-game-gym'])
    dest = HERE/'qwen_gym'
    dest.mkdir(exist_ok=True)
    for name, data in (('kernel-metadata.json',meta), (meta['code_file'],book)):
        (dest/name).write_text(json.dumps(data, indent=2,ensure_ascii=False)+'\n')


if __name__=='__main__':
    build()
