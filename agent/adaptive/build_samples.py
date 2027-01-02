"""Build a CPU-only benchmark using the actual practice-independent sample path."""
from build import HERE, check_globals, md, code, json


def build(*, calibration=False):
    folder = HERE/'quick_entry'
    meta = json.loads((folder/'kernel-metadata.json').read_text())
    book = json.loads((folder/meta['code_file']).read_text())
    setup = (HERE/'jam_audit/calibrate.py').read_text()
    setup = (setup[setup.index('import json'):setup.index('manifest, =')] +
             setup[setup.index('harness_file, ='):setup.index('sys.path[:0]')] +
             'sys.path.insert(0,str(harness))\n')
    cells = [md("""# GGA sample check

Play the four published sample games on Kaggle CPU. The participant kit omits
the official readers. Save visible screens for a separate practice review.
Run the same dispatcher across all games. Unknown games and Qwen are outside this check.
Sample code comes directly from [Quick Start V3](https://www.kaggle.com/code/bayazidhs/gga-quick-start-v3)
and retains its [upstream credits](https://www.kaggle.com/code/ozertuu/gga-agent-0-429).
These results use one requested seed. They cannot predict the hidden-game score.
"""),code(setup)]
    cells.append(code("SECONDS = 22\nCAPTURE_EVERY = 5\n" if calibration else
                      "SECONDS = 600\nCAPTURE_EVERY = 10\n"))
    cells.extend(book['cells'][18:27])
    cells.append(code((HERE/'sample_check.py').read_text()))
    check_globals(cells)
    book['cells'] = cells
    meta.update(id='bayazidhs/gga-sample-check-v1',title='GGA Sample Check V1',
                code_file='gga-sample-check-v1.ipynb',dataset_sources=[],kernel_sources=[],
                model_sources=[],keywords=[],enable_gpu=False)
    meta.pop('machine_shape',None)
    dest = HERE/'samples'
    if calibration:
        from pathlib import Path
        dest = Path('/dev/shm/gga-sample-preview')
        meta.update(id='bayazidhs/gga-sample-display-v1',title='GGA Sample Display V1',
                    code_file='gga-sample-display-v1.ipynb')
    dest.mkdir(exist_ok=True)
    for name,data in [('kernel-metadata.json',meta),(meta['code_file'],book)]:
        (dest/name).write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')


if __name__=='__main__':
    import sys
    build(calibration='--calibration' in sys.argv)
