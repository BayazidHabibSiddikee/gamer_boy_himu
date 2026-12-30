"""Package standalone Kaggle notebooks. This only transforms source text."""
import builtins
import json
import symtable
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


def check_globals(cells):
    """Catch names lost when a notebook omits a cell from the source agent."""
    def check(source, name):
        module = symtable.symtable(source, name, 'exec')
        bound = set(dir(builtins)) | {'__file__'}
        bound.update(s.get_name() for s in module.get_symbols()
                     if s.is_imported() or s.is_assigned() or s.is_namespace())
        pending, missing = [module], set()
        while pending:
            scope = pending.pop()
            pending.extend(scope.get_children())
            missing.update(s.get_name() for s in scope.get_symbols()
                           if s.is_global() and s.is_referenced() and s.get_name() not in bound)
        if missing:
            raise ValueError(f'Unbound globals in {name}: {sorted(missing)}')

    shared = []
    for item in cells:
        if item['cell_type'] != 'code':
            continue
        source = ''.join(item['source'])
        if source.startswith('%%writefile '):
            header, body = source.split('\n', 1)
            check(body, header)
        else:
            shared.append(source)
    check('\n'.join(shared), 'notebook')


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


def build(practice, panel='confirmation', *, second_seed_dir=None):
    targets = {
        'confirmation': ('practice', 'GGA Paired Practice Lab V2'),
        'sustain': ('sustain', 'GGA Paired Sustain Check V1'),
        'handoff': ('handoff', 'GGA Opening Comparison V3'),
        'quick_sustain': ('quick_sustain', 'GGA Quick Start Endurance V3'),
        'jam': ('jam', 'GGA Open Jam Holdout V3'),
        'holds': ('hold_screen', 'GGA Key Hold Comparison V4'),
    }
    long_run = panel == 'quick_sustain'
    jam = panel == 'jam'
    holds = panel == 'holds'
    quick_entry = not practice and panel == 'handoff'
    use_v3 = panel == 'handoff' or long_run or jam
    if practice:
        directory, title = targets[panel]
    elif quick_entry:
        directory, title = 'quick_entry', 'GGA Quick Start V3'
    else:
        directory, title = 'submission', 'GGA Adaptive Generalist V2'
    if second_seed_dir is not None:
        if not jam:
            raise ValueError('Only Open Jam uses a separate run per seed')
        title += ' Seed 5801'
    slug = title.lower().replace(' ','-')
    folder = HERE/directory if second_seed_dir is None else second_seed_dir
    folder.mkdir(exist_ok=True)
    meta = dict(META, id='bayazidhs/'+slug, title=title, code_file=slug+'.ipynb')
    meta.pop('docker_image',None)
    intro = """# """+title+"""

"""
    if practice:
        pack = ('alexchilton/gga-open-jam-games-test-set' if jam
                else 'dabblingfrancis/gga-practice-pack-fixed')
        meta['dataset_sources'] = [*meta['dataset_sources'],pack]
        if jam:
            from jam_plan import jam_plan, SEEDS, SECONDS
            games, scales, limits = jam_plan()
            seed_index = int(second_seed_dir is not None)
            seed = SEEDS[seed_index]
            intro += f"""**Reserved games for a frozen candidate, seed {seed}.** Compare the V6 generalist with the Quick Start V3 wrapper using the same model. Run after reviewing [the reader calibration](https://www.kaggle.com/code/bayazidhs/gga-open-jam-calibration-v1) and the development comparisons. Each arm plays 23 games for 120 seconds. Allow 92 minutes of game time plus startup and browser overhead. The sum of the per-episode time limits is {2*sum(limits.values())/3600:.1f} hours. Use an offline Kaggle RTX PRO 6000.

The other notebook runs seed {SEEDS[1-seed_index]} in the opposite order. The individual reports each cover one seed. Use the two saved `episodes.json` files with `agent/adaptive/jam_plan.py` for the combined decision.

Compare raw scores within each game. The reference policies are simple scripts, so both agents may hit the normalized ceiling. Read `paired.csv` alongside `summary.json`. Review missing readings and seed disagreements. Keep these games out of training. A two-minute comparison cannot establish ten-minute performance or a competition ranking.

Games and readers come from [Alex Chilton's GGA Open Jam Games Test Set](https://www.kaggle.com/datasets/alexchilton/gga-open-jam-games-test-set). The pack has its own scoring and licenses. This private notebook does not submit to the competition.
"""
        elif holds:
            intro += """**Check whether long key holds need planner feedback.** V6 and V4 use the original opening policy, Qwen model and controller. V4 reminds the planner when a key has stayed down for 20 seconds. The planner decides whether to keep holding it. The two practice games had the longest repeated holds in the [previous analysis](https://www.kaggle.com/code/bayazidhs/gga-sequence-timing-v1).

Run offline on Kaggle RTX PRO 6000. Twelve ten-minute rounds take two hours of game time plus startup and browser overhead. Check `events.hold_reminders` in episodes.json before attributing differences to this change. Inspect raw points by seed and game. This targeted development run cannot establish generalization or authorize submission.

Practice data from [Francis's fixed pack](https://www.kaggle.com/datasets/dabblingfrancis/gga-practice-pack-fixed). Keep gameplay exports private.
"""
        elif long_run:
            intro += """**Full-length comparison for [Quick Start V3](https://www.kaggle.com/code/bayazidhs/gga-quick-start-v3).** Run on Kaggle RTX PRO 6000 with internet off. The model and gameplay code match the candidate. Both arms use Qwen and the same eight practice games as the earlier sustain run. Seeds 3671 and 3967 are fresh. Allow 5 hours 20 minutes of gameplay plus model startup and browser overhead.

Check `summary.json` and `paired.csv` at ten minutes before interpreting `timing.json`. The timing report shows whether early leads last and how many automatic inputs occur after 75 seconds. Check that V3 still gains points in games that need restarts. This is a development comparison on familiar games. It cannot submit an entry.

Practice data from [Francis's fixed pack](https://www.kaggle.com/datasets/dabblingfrancis/gga-practice-pack-fixed), based on [teddybrown414](https://www.kaggle.com/datasets/teddybrown414/gga-practice-pack). Keep gameplay exports private while reviewing each game's license.
"""
        elif panel == 'handoff':
            intro += """**Compare V6 with V3 on Kaggle.** Both use the original V6 Qwen policy. V3 allows up to three automatic start attempts when the first option is a key and six when it is a click. Automatic inputs stop once the model takes over. The comparison uses 14 previously studied games, two fresh seeds and 75 seconds per episode. Allow 70 minutes of game time plus startup. Use RTX PRO 6000 with internet off.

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
    elif quick_entry:
        intro += """**Competition candidate awaiting full Qwen evaluation.** Run [Opening Comparison V3](https://www.kaggle.com/code/bayazidhs/gga-opening-comparison-v3) first. Review both seeds and follow up with full-length games. The scripted Game Gym results alone cannot predict the competition score.

Four released games retain their original solvers. On unfamiliar games the V6 Qwen player takes control after up to three automatic key-first attempts or six click-first attempts. Once it takes over, the wrapper stops sending extra inputs. This entry excludes experimental pointer corrections, numeric start handling and the V2 policy.

Use an offline RTX PRO 6000 session with the attached inputs. Before a competition submission check for a successful saved run, `model=ready` and `submission.parquet`. A quick save leaves these checks outstanding.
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
    if jam:
        cells += [md('## Fixed game and seed list'),
                  code(f"GAME_IDS = {games!r}\nSEEDS = ({seed},)\nSEED_INDEX = {seed_index}\n"
                       f"SECONDS = {SECONDS}\nFRAME_SPACING = 4.0\nWALL_LIMITS = {limits!r}\n"
                       f"JAM_SCALES = {scales!r}\n")]
    elif holds:
        cells += [md('## Matched ten-minute rounds'),
                  code("GAME_IDS = ('zero_volt_x', 'bounce_back')\nSEEDS = (6113, 6343, 6571)\n"
                       "SECONDS = 600\nFRAME_SPACING = 2.0\n")]
    elif practice:
        settings = (HERE/'settings.py').read_text()
        selected = 'sustain' if long_run else panel
        settings = change(settings, "PANEL = 'confirmation'", f"PANEL = '{selected}'")
        if long_run:
            settings = change(settings, "'sustain': (2027, 2369)", "'sustain': (3671, 3967)")
        cells += [md('## 1 · Configure the collection\n\nCheck the printed panel and game count before interpreting results.'),
                  code(settings)]
    cells += [md('## Offline runtime and model inputs'),code(CELLS[6])]
    if practice:
        cells += [code((HERE/('jam_install.py' if jam else 'install.py')).read_text())]
    cells += [md('## Start the model server\n\nThe server loads the offline weights in the background. Startup time counts against the budget.'),
              code(CELLS[8]), md('## Model interface'), code(CELLS[10]), md(CELLS[12]),
              code(core())]
    if holds:
        cells += [md('## Track held inputs using observations only'),
                  code((HERE/'sequences/held_keys.py').read_text()),
                  code((HERE/'sequences/coach.py').read_text())]
    elif not (quick_entry or long_run or jam):
        cells += [md('## V2 · Decide whether a planned action is still valid\n\nThe planner can take several seconds. Compare the screen it saw with the current view before executing a turn. Treat a repeated route as a signal to replan. Movement by itself does not measure success.'),
                  code((HERE/'decision.py').read_text())]
    cells += [md('## Start screens and control options')]
    cells += [code(CELLS[i]) for i in range(14,19)]
    opener = CELLS[19]
    if not (quick_entry or long_run or jam or holds):
        opener = change(opener, 'MODEL_AGENT = QwenAgent', 'MODEL_AGENT = AdaptiveQwen')
    opener = change(opener, 'def __init__(self):','def __init__(self, model_cls=MODEL_AGENT):')
    opener = change(opener, 'self.gemma = MODEL_AGENT()', 'self.gemma = model_cls()')
    cells += [code(opener)]
    if use_v3:
        cells += [md('## V3 · Hand control to the model earlier'),
                  code((HERE/'quick_start.py').read_text())]
    if practice:
        if holds:
            players = "PLAYERS = {'v6': (Agent, QwenAgent), 'v4': (Agent, HoldAwareQwen)}"
        elif use_v3:
            players = "PLAYERS = {'v6': (Agent, QwenAgent), 'v3': (QuickStartAgent, QwenAgent)}"
        else:
            players = "PLAYERS = {'v6': (Agent, QwenAgent), 'v2': (Agent, AdaptiveQwen)}"
        collector = (HERE/'practice.py').read_text()
        report = (HERE/('jam_report.py' if jam else 'report.py')).read_text()
        if holds:
            collector = change(collector, "    row.update(raw=game.best_value,",
                               "    row.update(reminder_times=getattr(player.gemma,'reminder_times',[]), raw=game.best_value,")
            report = change(report, 'print(json.dumps(summary,indent=2))',
                            (HERE/'sequences/report.py').read_text() + '\nprint(json.dumps(summary,indent=2))')
        if jam:
            collector = change(collector, 'SECONDS*2 + 70', 'WALL_LIMITS[game_id]')
            collector = change(collector, '(i+j)%2', '(i+SEED_INDEX)%2')
            collector = change(collector, "['scoring'].get('floor',0)", "['scoring']['idle']")
            collector = change(collector, 'row.update(raw=game.best_value,',
                               "row.update(states=stats.get('state_s') or {}, raw=game.best_value,")
            report += "\nwrite_jam_report(records, PLAYERS, GAME_IDS, SEEDS, SECONDS, JAM_SCALES, WORKING_DIR)\n"
        cells += [code(players + '\n'),
                  md('## Collect paired gameplay\n\nEach arm uses the generalist, with titles and identifiers withheld. Reference values are used for reporting only.'),
                  code(collector),
                  md('## Compare raw wins and identify clipped scores' if jam else
                     '## Compare raw values and normalized scores\n\nBoth seeds must improve on average. A gain driven entirely by one game is insufficient.'),
                  code(report)]
        if long_run:
            timing = (HERE/'horizons/timing.py').read_text()
            timing, _ = timing.split("if __name__=='__main__':")
            timing += """if complete:
    audit_timing(WORKING_DIR/'episodes.json', WORKING_DIR, tuple(PLAYERS), SEEDS)
"""
            cells += [md('## Compare early leads with the final result'), code(timing)]
    else:
        cells += [cell(BASE['cells'][i]['cell_type'], CELLS[i]) for i in range(20,31)]
        router = CELLS[31]
        if quick_entry:
            router = change(router, 'StartStepAgent = Agent', 'StartStepAgent = QuickStartAgent')
        cells += [code(router)]
    cells += [md('## Appendix · Source credits and historical experiments\n\n'+
                 CELLS[0].split('---\n',1)[-1]+'\n'+'\n'.join(CELLS[1:5]))]
    if not practice:
        serve = change(CELLS[33], '    MANAGER.wait_until(SERVE_AT_S)',
                       """    ready = MANAGER.wait_until(SERVE_AT_S)
    if not RERUN and not ready:
        raise RuntimeError('Model failed to load before startup deadline. Inspect serve.log.')""")
        cells += [md('## Serve the competition agent'),code(serve)]
    check_globals(cells)
    notebook = dict(nbformat=4,nbformat_minor=4,cells=cells,metadata={
        'kernelspec':dict(display_name='Python 3',language='python',name='python3'),
        'language_info':dict(name='python')})
    (folder/meta['code_file']).write_text(json.dumps(notebook,indent=1,ensure_ascii=False)+'\n')
    (folder/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(meta['id'],len(cells),'cells')


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--second-seed-dir', type=Path, help='Also build Open Jam seed 5801 here')
    options = parser.parse_args()
    build(False)
    build(True)
    build(True, 'sustain')
    build(True, 'handoff')
    build(False, 'handoff')
    build(True, 'quick_sustain')
    build(True, 'jam')
    build(True, 'holds')
    if options.second_seed_dir:
        build(True, 'jam', second_seed_dir=options.second_seed_dir)
