"""Package the existing opening wrappers for a Kaggle CPU comparison."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
GYM = HERE.parents[1] / 'training/kaggle-gym-demonstrations-v1'


def read(folder):
    meta = json.loads((folder / 'kernel-metadata.json').read_text())
    return meta, json.loads((folder / meta['code_file']).read_text())


def code(text):
    return dict(cell_type='code', source=text.splitlines(True), metadata={},
                execution_count=None, outputs=[])


def save(folder, slug, title, notebook):
    metadata = dict(meta, id='bayazidhs/'+slug, title=title, code_file=slug+'.ipynb')
    folder.mkdir(exist_ok=True)
    for filename, obj in [('kernel-metadata.json', metadata), (metadata['code_file'], notebook)]:
        (folder/filename).write_text(json.dumps(obj,indent=1,ensure_ascii=False)+'\n')


meta, gym = read(GYM)
_, opening = read(HERE / 'handoff')
cells = opening['cells']


def select(prefix):
    cell, = [c for c in cells if ''.join(c['source']).startswith(prefix)]
    return cell


intro = """# GGA Gym Handoff V1

Compare two ways of getting past the opening screen in 20-second episodes.
Both use the same scripted player from [Game Gym](https://www.kaggle.com/datasets/abishek9324/gga-game-gym)
after handoff. V6 can keep sending automatic probes. V3 limits attempts
and gives the player exclusive control after the handoff. The scripted player
has game-specific knowledge. Results apply only to this comparison.

The opening wrappers come from [Opening Comparison V3](https://www.kaggle.com/code/bayazidhs/gga-opening-comparison-v3)
and derive from [Ertuğrul Özer's notebook](https://www.kaggle.com/code/ozertuu/gga-agent-0-429).
The original perception, action and start modules retain their source comments.
This private notebook runs offline on Kaggle CPU. It has no submission entry point.
"""
book = dict(gym, cells=[
    dict(cell_type='markdown', metadata={}, source=intro.splitlines(True)),
    gym['cells'][2],
    select("Path('/kaggle/working/o1').mkdir"),
    *[select('%%writefile /kaggle/working/o1/' + name + '.py')
      for name in ('o1_perception', 'o1_actions', 'o1_agent')],
    code((HERE/'gym_teacher.py').read_text()),
    code(''.join(select('MODEL_AGENT = AdaptiveQwen')['source']).replace(
        'MODEL_AGENT = AdaptiveQwen', 'MODEL_AGENT = GymPlayer', 1)),
    select('"""V3 opening policy'),
    code((HERE/'gym_compare.py').read_text()),
])
save(HERE/'gym', 'gga-gym-handoff-v1', 'GGA Gym Handoff V1', book)

# Keep the first comparison frozen. Reuse its game driver with a different
# pair of wrappers and log the actual inputs on both sides of the handoff.
intro = """# GGA Number Start V1

Compare V3 with one change. A number key explicitly named in the start
instructions takes priority over the fallback guesses. Both arms use
the same Game Gym player. Check which input was actually accepted and
whether the scripted player then attempts paddle movement.

""" + intro[intro.index('The opening wrappers'):]
intro += '\nScripted player from [Game Gym](https://www.kaggle.com/datasets/abishek9324/gga-game-gym).\n'
driver = (HERE/'gym_compare.py').read_text().split('def play(',1)[1].split('rows, pairs =',1)[0]
driver = 'seconds = 20\n\n\ndef play(' + driver
driver = driver.replace("Agent if arm == 'v6' else QuickStartAgent",
                        "QuickStartAgent if arm == 'v3' else NumberStartAgent")
driver = driver.replace("            row['steps'] += 1", """            row['steps'] += 1
            if action.tool != 'skip' and outcome.get('ok'):
                kind = 'player' if player.gemma.steps != before else 'automatic'
                row.setdefault(kind, [obs.elapsed_s, action.tool, action.params])
                if kind == 'player' and action.tool == 'hold_keys':
                    row['player_holds'] = row.get('player_holds',0)+1""")
assert 'NumberStartAgent' in driver and 'player_holds' in driver
book['cells'][0]['source'] = intro.splitlines(True)
book['cells'][-1:] = [code((HERE/'number_start.py').read_text()),
                      code(driver + (HERE/'key_compare.py').read_text())]
save(HERE/'number', 'gga-number-start-v1', 'GGA Number Start V1', book)
