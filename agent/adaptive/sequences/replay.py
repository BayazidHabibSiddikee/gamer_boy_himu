"""Verify input timing from the two files exported by the sequence audit."""
import argparse
import gzip
import json
from pathlib import Path

from audit import audit
from held_keys import KeyHistory


def replay(rows):
    """Replay only simple 1.6s holds, breaking continuity for unknown inputs."""
    history = KeyHistory()
    longest = {}
    notices = []
    for row in rows:
        if row['tool'] == 'skip':
            continue
        steps = row['params'].get('steps', [])
        if (row['tool'] != 'sequence' or len(steps) != 2 or
                steps[0].get('duration_ms') != 1600 or
                steps[1].get('keys') or steps[1].get('buttons')):
            history.reset()
            continue
        frame = row['applied_frame']
        if frame >= 12000:
            break
        step = dict(steps[0], end_frame=frame+32)
        history.observe(frame, step, [step], row)
        for key, (start, _) in history.active.items():
            if frame-start > longest.get(key, {}).get('frames', 0):
                longest[key] = dict(start=start, last_request=frame, frames=frame-start)
        if history.reminder(20):
            notices.append(frame)
    return dict(holds={k:v for k,v in longest.items() if v['frames'] >= 400},
                reminder_opportunities=notices)


def verify(folder):
    timings = json.loads((folder/'sequence-timing.json').read_text())
    results = {}
    with gzip.open(folder/'commands.jsonl.gz','rt') as stream:
        for line in stream:
            name, rows = json.loads(line)
            if name in results or audit(rows) != timings[name]:
                raise ValueError(name)
            results[name] = dict(timings[name], **replay(rows))
    if len(results) != 32 or set(results) != set(timings):
        raise ValueError('Expected all 32 archived episodes')
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--check', type=Path, help='Compare the full replay with a saved report')
    args = parser.parse_args()
    results = verify(args.folder)
    if args.check is None:
        print(json.dumps(results, indent=2))
    else:
        saved = json.loads(args.check.read_text())
        changed = sorted(name for name in set(saved) | set(results)
                         if saved.get(name) != results.get(name) or name not in results)
        if changed:
            raise SystemExit(f'Replay mismatch in {changed}')
        print(f'Kaggle counts and replay fields verified for {len(results)} episodes.')
