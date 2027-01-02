"""Build the private CPU training notebook. No data loading or execution."""
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
AGENT = HERE.parents[1]/'agent/adaptive'
sys.path.insert(0,str(AGENT))
# Import the shared source builder by path to avoid shadowing this file.
import importlib.util
spec = importlib.util.spec_from_file_location('source_agent',AGENT/'build.py')
source = importlib.util.module_from_spec(spec)
spec.loader.exec_module(source)
code, md = source.code, source.md


def build():
    core = source.core()
    tracker = ('# Tracker from Bayazid V6, derived from Ertuğrul Özer and QwenFN.\n'
               +core[core.index('import collections as _collections'):core.index('_SAFE_BUILTINS =')]
               +core[core.index('class Blob:'):core.index('def ctl_palette(')]
               +core[core.index('def update_motion('):core.index('def lead(state,')])
    cells = [
        md("""# GGA Motion Lead V1

Fit a neural motion predictor on real gameplay with the same pixel tracker as the
[Qwen competition agent](https://www.kaggle.com/code/bayazidhs/gga-strong-generalist-candidate-v1/versions/6).
Tracker adapted from [Ertuğrul Özer](https://www.kaggle.com/code/ozertuu/gga-agent-0-429)
and [QwenFN](https://www.kaggle.com/code/nihilisticneuralnet/gga-qwenfn-agent).
Inputs are [visual trajectories](https://www.kaggle.com/datasets/sefacicek46/gga-visual-action-gameplay-trajectories)
and [private recordings](https://www.kaggle.com/code/bayazidhs/gga-gym-demonstrations-v1)
of [Game Gym](https://www.kaggle.com/datasets/abishek9324/gga-game-gym).
All code runs offline on Kaggle CPU.

The prediction target is a matched patch center 200 ms ahead on a 0–999 grid.
Associations are approximate. Unmatched targets and static patches are excluded.
The evaluation measures tracking accuracy under those conditions. It cannot tell us
whether an agent earned more points. Bubble Merge and Paddle Duel stay out of fitting.
"""),
        code(tracker),code((HERE/'motion.py').read_text()),
        md('## Collect motion tracks from pixels'),
        code((HERE/'extract.py').read_text()),
        md('## Train, withhold whole games and export the inference weights'),
        code((HERE/'fit.py').read_text())]
    source.check_globals(cells)
    dest = HERE/'kaggle'
    dest.mkdir(exist_ok=True)
    meta = dict(id='bayazidhs/gga-motion-lead-v1',title='GGA Motion Lead V1',
                code_file='gga-motion-lead-v1.ipynb',language='python',kernel_type='notebook',
                is_private=True,enable_gpu=False,enable_tpu=False,enable_internet=False,
                dataset_sources=['sefacicek46/gga-visual-action-gameplay-trajectories'],
                kernel_sources=['bayazidhs/gga-gym-demonstrations-v1'],
                competition_sources=[],model_sources=[])
    book = dict(nbformat=4,nbformat_minor=4,metadata=source.BASE['metadata'],cells=cells)
    for name,obj in [('kernel-metadata.json',meta),(meta['code_file'],book)]:
        (dest/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')


if __name__=='__main__':
    build()
