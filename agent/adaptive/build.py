"""Package standalone Kaggle notebooks. This only transforms source text."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent/'kaggle-strong-generalist-v1'
META = json.loads((PARENT/'kernel-metadata.json').read_text())
BASE = json.loads((PARENT/META['code_file']).read_text())
CELLS = [''.join(c['source']) for c in BASE['cells']]


def change(src, old, new):
    if src.count(old) != 1:
        raise ValueError(f'Unexpected V6 source around {old!r}')
    return src.replace(old,new)


def cell(kind, source):
    record = dict(cell_type=kind, metadata={}, source=source.splitlines(keepends=True))
    if kind=='code':
        record.update(execution_count=None,outputs=[])
    return record


def code(src):
    return cell('code',src)


def md(src):
    return cell('markdown',src)


def core():
    # Branch inside the shared source only for the new policy. A practice
    # episode may select the original agent without changing module globals.
    src = change(CELLS[13], 'comp = Compiler(W, H, self.table, self.pointer, self.box)',
                 "comp = getattr(self, 'compiler_cls', Compiler)(W, H, self.table, self.pointer, self.box)")
    src = change(src, 'def parse_program(text):', 'def parse_program(text, *, numeric_keys=False):')
    src = change(src, '        nums = [float(a) for a in args if _NUM.match(a)]',
                 """        # Preserve a leading digit key, e.g. 'tap 2 3' or 'hold 1 250'.
        if (numeric_keys and verb in ('tap','press','key','keys','hold') and args
                and re.fullmatch('[0-9]', args[0])):
            args[0] = 'Digit' + args[0]
        nums = [float(a) for a in args if _NUM.match(a)]""")
    start = src.index('class QwenAgent:')
    src = src[:start] + src[start:].replace('parse_program(', 'self._parse(')
    src = change(src, 'class QwenAgent:', """class QwenAgent:
    def _parse(self, text):
        return parse_program(text, numeric_keys=getattr(self, 'adaptive', False))
""")
    # Make a bad agent step visible in the practice results, including
    # exceptions that the upstream agent safely turns into skips.
    src = change(src, "            print('agent error:',", """            self.step_errors = getattr(self, 'step_errors', 0) + 1
            print('agent error:',""")
    return src


def build(practice, panel='confirmation'):
    targets = {
        'confirmation': ('practice', 'GGA Paired Practice Lab V2'),
        'sustain': ('sustain', 'GGA Paired Sustain Check V1'),
        'handoff': ('handoff', 'GGA Opening Comparison V3'),
    }
    directory, title = targets[panel] if practice else ('submission', 'GGA Adaptive Generalist V2')
    slug = title.lower().replace(' ','-')
    folder = HERE/directory
    folder.mkdir(exist_ok=True)
    meta = dict(META, id='bayazidhs/'+slug, title=title, code_file=slug+'.ipynb')
    meta.pop('docker_image',None)
    intro = """# """+title+"""

"""
    if practice:
        meta['dataset_sources'] = [*meta['dataset_sources'],'dabblingfrancis/gga-practice-pack-fixed']
        if panel == 'handoff':
            intro += """**Compare V2 with V3 on Kaggle.** Both use the same adaptive Qwen policy. V3 allows up to three automatic start attempts when the first option is a key and six when it is a click. Automatic inputs stop once the model takes over. The comparison uses 14 previously studied games, two fresh seeds and 75 seconds per episode. Allow 70 minutes of game time plus startup. Use RTX PRO 6000 with internet off.

Check `summary.json` for the score change and time to model control. Inspect `paired.csv` for each game's first gain, score and latency. A faster start alone does not establish a win. This notebook produces practice data only.

Practice data from [Francis's fixed pack](https://www.kaggle.com/datasets/dabblingfrancis/gga-practice-pack-fixed), based on [teddybrown414](https://www.kaggle.com/datasets/teddybrown414/gga-practice-pack). Keep gameplay exports private while reviewing each game's license.
"""
        elif panel == 'sustain':
            intro += """**Long-play follow-up check.** Select RTX PRO 6000, leave internet off and choose Save Version → Save & Run All. No Hugging Face secret is needed. This notebook never submits to the competition.

It runs the same eight games used in the short confirmation, with two fresh seeds and both policies for 600 seconds per episode. That is 5 hours 20 minutes of game time, plus model startup and browser overhead. This checks whether short-run gains persist through full episodes. These are follow-up games, not an independent holdout.

Open **Output → summary.json** for the paired decision, **paired.csv** for game-by-game results and **episodes/** for actions and sparse frames. Stop and inspect errors if an episode is incomplete. Practice scores cannot be converted to leaderboard rank.

Practice data from [Francis's fixed pack](https://www.kaggle.com/datasets/dabblingfrancis/gga-practice-pack-fixed), based on [teddybrown414](https://www.kaggle.com/datasets/teddybrown414/gga-practice-pack). Each game has its own license. Keep gameplay exports private while reviewing the sources.
"""
        else:
            intro += """**Use this notebook first.** Select RTX PRO 6000, leave internet off and choose Save Version → Save & Run All. No Hugging Face secret is needed. This is the practice notebook. It never submits to the competition.

The confirmation panel runs eight games with two seeds and two policies for 75 seconds each. Allow 40 minutes of game time plus startup and browser overhead. Development uses six games and 30 minutes of game time. The same Qwen server serves both arms. Games have fresh state and alternate which agent goes first. Scores are read by the practice harness outside the agent.

Open **Output → summary.json** for the decision, **paired.csv** for individual matches and **episodes/** for actions and sparse frames. Inspect errors before trusting any comparison. Keep the agent frozen for confirmation. References are provisional, and these scores cannot be converted to leaderboard rank.

Practice data from [Francis's fixed pack](https://www.kaggle.com/datasets/dabblingfrancis/gga-practice-pack-fixed), based on [teddybrown414](https://www.kaggle.com/datasets/teddybrown414/gga-practice-pack). Each game has its own license. Keep gameplay exports private while reviewing the sources.
"""
    else:
        intro += """**Competition notebook.** Use the attached inputs, RTX PRO 6000 and internet off. Choose Save Version → Save & Run All. Check the log for **model=ready**. A normal run creates the required placeholder file. Only Submit to Competition produces an official score. Wait for a free daily submission and review the practice comparison first.

The agent uses a vision-language model with an asynchronous planner and a fast controller. Four released games retain their credited solvers. Unfamiliar games use the adaptive policy below. The new policy remembers short loops, checks that delayed pointer targets are still in place, preserves drags until release and distinguishes number keys from repeat counts. It reads only the observations available to competitors. It needs no HF token, training data or practice pack.
"""
    intro += """
## Origin and changes

Adapted from [Bayazid's V6](https://www.kaggle.com/code/bayazidhs/gga-strong-generalist-candidate-v1/versions/6), derived from [Ertuğrul Özer's public notebook](https://www.kaggle.com/code/ozertuu/gga-agent-0-429). Upstream scores are historical results by their authors. The public baseline's credits and implementation notes follow in the appendix. Code changes here cover input parsing, control, planner feedback and evaluation. The spatial training experiment is separate.
"""
    cells = [md(intro)]
    if practice:
        settings = (HERE/'settings.py').read_text()
        settings = change(settings, "PANEL = 'confirmation'", f"PANEL = '{panel}'")
        cells += [md('## 1 · Configure the collection\n\nCheck the printed panel and game count before interpreting results.'),
                  code(settings)]
    cells += [md('## Offline runtime and model inputs'),code(CELLS[6])]
    if practice:
        cells += [code((HERE/'install.py').read_text())]
    cells += [md('## Start the model server\n\nThe server loads the offline weights in the background. Startup time counts against the budget.'),
              code(CELLS[8]), md('## Model interface'), code(CELLS[10]), md(CELLS[12]),
              code(core()),md('## V2 · Decide whether a planned action is still valid\n\nThe planner can take several seconds. Compare the screen it saw with the current view before executing a turn. Treat a repeated route as a signal to replan. Movement by itself does not measure success.'),
              code((HERE/'decision.py').read_text()),
              md('## Start screens and control options')]
    cells += [code(CELLS[i]) for i in range(14,19)]
    opener = change(CELLS[19], 'MODEL_AGENT = QwenAgent', 'MODEL_AGENT = AdaptiveQwen')
    opener = change(opener, 'def __init__(self):','def __init__(self, model_cls=MODEL_AGENT):')
    opener = change(opener, 'self.gemma = MODEL_AGENT()', 'self.gemma = model_cls()')
    cells += [code(opener)]
    if practice:
        if panel == 'handoff':
            cells += [md('## V3 · Hand control to the model earlier'),
                      code((HERE/'quick_start.py').read_text())]
            players = "PLAYERS = {'v2': (Agent, AdaptiveQwen), 'v3': (QuickStartAgent, AdaptiveQwen)}"
        else:
            players = "PLAYERS = {'v6': (Agent, QwenAgent), 'v2': (Agent, AdaptiveQwen)}"
        cells += [code(players + '\n'),
                  md('## Collect paired gameplay\n\nEach arm uses the generalist, with titles and identifiers withheld. Reference values are used for reporting only.'),
                  code((HERE/'practice.py').read_text()),
                  md('## Compare raw values and normalized scores\n\nBoth seeds must improve on average. A gain driven entirely by one game is insufficient.'),
                  code((HERE/'report.py').read_text())]
    else:
        cells += [cell(BASE['cells'][i]['cell_type'], CELLS[i]) for i in range(20,32)]
    cells += [md('## Appendix · Source credits and historical experiments\n\n'+
                 CELLS[0].split('---\n',1)[-1]+'\n'+'\n'.join(CELLS[1:5]))]
    if not practice:
        serve = change(CELLS[33], '    MANAGER.wait_until(SERVE_AT_S)',
                       """    ready = MANAGER.wait_until(SERVE_AT_S)
    if not RERUN and not ready:
        raise RuntimeError('Model failed to load before startup deadline. Inspect serve.log.')""")
        cells += [md('## Serve the competition agent'),code(serve)]
    notebook = dict(nbformat=4,nbformat_minor=4,cells=cells,metadata={
        'kernelspec':dict(display_name='Python 3',language='python',name='python3'),
        'language_info':dict(name='python')})
    (folder/meta['code_file']).write_text(json.dumps(notebook,indent=1,ensure_ascii=False)+'\n')
    (folder/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(meta['id'],len(cells),'cells')


if __name__=='__main__':
    build(False)
    build(True)
    build(True, 'sustain')
    build(True, 'handoff')
