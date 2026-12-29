"""Package training notebooks from source. This builder reads text only."""
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent


def build(gym):
    title = 'GGA Episodic Controller V1' if gym else 'GGA Episodic Baseline V1'
    slug = title.lower().replace(' ', '-')
    dest = HERE / ('gym' if gym else 'baseline')
    dest.mkdir(exist_ok=True)
    cells = []

    def cell(kind, source):
        row = dict(cell_type=kind,source=(source.strip()+'\n').splitlines(keepends=True),metadata={})
        if kind=='code':
            row.update(outputs=[],execution_count=None)
        cells.append(row)

    cell('markdown', f"""# {title}

Train a small model to rank the last 48 moves and learn when it should ask the main player to make a fresh decision. Choose **Kaggle CPU**, leave internet off and save a full run. This research notebook never submits a competition entry.

""" + ("""Use the clean episodes from [Gym Demonstrations](https://www.kaggle.com/code/bayazidhs/gga-gym-demonstrations-v1) and the original four sample games. The next two games, Paddle Duel and Bubble Merge, remain out of training. Source games and teachers come from [GGA Game Gym](https://www.kaggle.com/datasets/abishek9324/gga-game-gym).""" if gym else
        """This control uses only the original four sample games. Keep this version to see how much the broader demonstration set changes the result."""))
    cell('code',f'USE_GYM = {gym}')
    for f,text in [
        ('memory',"""## Retrieval

The model looks at changes in the current screen, recent controls, and earlier examples of similar situations. It uses no score, game ID or future observations. It only proposes actions already seen within this episode."""),
        ('examples',"""## Prepare examples in order

Reset at game boundaries and gaps. Exclude exact duplicates across the training and evaluation frames. The original four-game archive compresses actions. Its scores measure agreement with abbreviated labels. The Gym set retains complete input sequences. Screen observations precede the applied action."""),
        ('fit',"""## Learn whether a prior move fits

Give the model a separate choice for a move it has never seen. Train for 32 fixed epochs. Weight each example by game and active versus idle frequency. Save a PyTorch checkpoint and weights for a small NumPy runtime."""),
        ('evaluate',"""## Compare against three inexpensive policies

Check precision and coverage against repeating the last move, the most frequent move and the continuation of the longest matching action history. Compare on exactly the decisions the model would take. A match requires the same key or button, sequence and tool, with locations rounded to 8-pixel bins and hold durations to 50 ms. Abstentions still count toward the coverage denominator.

The history contains earlier recorded moves, which a deployed agent must generate for itself. These results only screen candidates for live play. Open **metrics.json** for per-game results and **streams.json** for data coverage.""")]:
        cell('markdown',text)
        cell('code',(HERE/(f+'.py')).read_text())
    notebook = dict(nbformat=4,nbformat_minor=4,cells=cells,metadata={
        'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'},
        'language_info':{'name':'python'}})
    meta = dict(id='bayazidhs/'+slug,title=title,code_file=slug+'.ipynb',language='python',
        kernel_type='notebook',is_private=True,enable_gpu=False,enable_internet=False,
        dataset_sources=['bayazidhs/gga-temporal-traces-v1'],
        kernel_sources=['bayazidhs/gga-gym-demonstrations-v1'] if gym else [],
        model_sources=[],competition_sources=[])
    (dest/meta['code_file']).write_text(json.dumps(notebook,indent=1,ensure_ascii=False)+'\n')
    (dest/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(dest.name,meta['id'],len(cells),'cells')


if __name__ == '__main__':
    build(False)
    build(True)
