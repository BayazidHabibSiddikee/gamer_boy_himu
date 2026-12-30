"""Check when a later command preempts the final active step in a saved sequence."""
from collections import Counter
import gzip
import json
from pathlib import Path


def last_input(steps):
    # gga.inputs.schedule rounds the cumulative duration to the nearest
    # frame, ties to even. Same-frame conflicts can only delay a step.
    elapsed_ms = 0
    last = None
    for step in steps:
        duration = (step['duration_frames'] * 50 if 'duration_frames' in step
                    else step['duration_ms'])
        if step.get('keys') or step.get('buttons'):
            last = round(elapsed_ms / 50), duration
        elapsed_ms += duration
    return last


def audit(rows):
    counts = Counter()
    commands = [r for r in rows if r['tool'] != 'skip']
    streak = longest = 0
    for old, new in zip(commands, commands[1:]):
        repeated = False
        if old['tool'] == 'sequence':
            counts['followed_sequences'] += 1
            target = last_input(old['params']['steps'])
            gap = new['applied_frame'] - old['applied_frame']
            if gap <= 0:
                raise ValueError('Non-increasing application frame')
            # The driver holds back a step due on the replacement frame.
            if target and target[0] >= gap:
                counts['preempted'] += 1
                if new['tool'] == 'sequence' and new['params'] == old['params']:
                    counts['identical'] += 1
                    if target[1] >= 200:
                        repeated = True
                        counts['identical_long'] += 1
                        if old['mode'] == new['mode'] == 'ctl':
                            counts['controller_long'] += 1
        streak = streak + 1 if repeated else 0
        longest = max(streak, longest)
    return dict(counts, longest_chain=longest)


def summarize(manifest, seeds, duration, archive=None):
    records = json.loads(manifest.read_text())
    games = {r['game'] for r in records}
    expected = {(g,s,a) for g in games for s in seeds for a in ('v6','v2')}
    if (len(records) != len(expected) or len(games) != 8 or
            {(r['game'],r['seed'],r['arm']) for r in records} != expected):
        raise ValueError('Incomplete panel')
    results = {}
    for rec in records:
        name = '{game}-{seed}-{arm}'.format(**rec)
        with (manifest.parent/'episodes'/name/'steps.jsonl').open() as stream:
            rows = [json.loads(line) for line in stream]
        if (rec['error'] or rec['seconds'] != duration or rec['rejected'] or
                len(rows) != rec['decisions'] or not all(r['ok'] for r in rows) or
                any(round(r['seconds']*20) != r['frame'] for r in rows)):
            raise ValueError(name)
        results[name] = audit(rows)
        if archive is not None:
            # Keep action records together. The original output interleaves
            # these files with thousands of screenshots on separate pages.
            archive.write(json.dumps([name, rows],separators=(',',':')) + '\n')
    return results


if __name__ == '__main__':
    manifest, = Path('/kaggle/input').rglob('episodes.json')
    with gzip.open('/kaggle/working/commands.jsonl.gz','wt') as archive:
        report = summarize(manifest, (2027,2369), 600, archive)
    Path('/kaggle/working/sequence-timing.json').write_text(json.dumps(report,indent=2)+'\n')
    for name, counts in report.items():
        if counts.get('identical_long'):
            print(name, counts, flush=True)
