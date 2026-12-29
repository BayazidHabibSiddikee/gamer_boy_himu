"""Causal action retrieval. Only recorded inputs and previous observations enter memory."""
from collections import Counter, deque
import json
import numpy as np

WINDOW, LIMIT, CUTOFF = 48, 12, 0.85
IDLE = {'skip', 'wait'}


def signature(action):
    """Retain key combinations, duration bins, click location and all sequence steps."""
    def normal(k, v):
        if isinstance(v, list):
            return tuple(normal('', x) for x in v)
        if isinstance(v, dict):
            return tuple(sorted((name, normal(name, x)) for name, x in v.items()))
        if k in ('duration_ms', 'hold_ms'):
            return round(v / 50)
        if k in ('x', 'y', 'x2', 'y2'):
            return round(v / 8)
        return v
    return action['tool'], normal('', action['params'])


def point(action):
    p = action['params']
    for step in p.get('steps', [p]):
        if 'x' in step and 'y' in step and (step.get('buttons') or 'steps' not in p):
            return step['x'], step['y']
    return None


def view(rgb):
    # All callers supply the same 96 x 64 thumbnail. Average over 4 x 4 blocks.
    return rgb.astype(np.float32).reshape(16, 4, 24, 4, 3).mean((1, 3)) / 255


class Memory:
    def __init__(self):
        self.history = deque(maxlen=WINDOW)

    def remember(self, screen, action):
        self.history.append((screen, signature(action), action))

    def candidates(self, screen, width, height, pending):
        # Newest first. One representative per signature avoids giving an action
        # more voting power solely because the last few frames were identical.
        history = list(reversed(self.history))
        if not history:
            return [], []
        keys = [r[1] for r in history]
        frames = np.stack([r[0] for r in history])
        differences = np.abs(frames - screen)
        dist = differences.mean((1,2,3))
        top = differences.mean(-1).max((1,2))
        if len(history) > 1:
            vel = frames[:-1] - frames[1:]
            motion = np.abs(vel - (screen - frames[0])).mean((1,2,3))
        else:
            motion = []
        groups = {}
        for i, key in enumerate(keys):
            groups.setdefault(key, []).append(i)
        transitions = []
        for length in (1, 2, 4):
            successors = Counter(keys[j] for j in range(len(keys)-length)
                                 if keys[j+1:j+1+length] == keys[:length])
            transitions.append((sum(successors.values()), successors))
        rows, actions = [], []
        for key, indices in list(groups.items())[:LIMIT]:
            first, closest = indices[0], min(indices, key=lambda i: dist[i])
            action = history[first][2]
            xy = point(action)
            patch = 0.
            if xy:
                x = min(23, max(0, int(24 * xy[0]/width)))
                y = min(15, max(0, int(16 * xy[1]/height)))
                patch = differences[first, max(0,y-1):y+2, max(0,x-1):x+2].mean()
            # A suffix of length n matches when the n moves immediately
            # preceding a previous candidate equal the last n observed moves.
            matches = []
            for i in indices:
                n = 0
                while i+n+1 < len(keys) and n < 8 and keys[i+n+1] == keys[n]:
                    n += 1
                matches.append(n)
            # Count outcomes of past situations only. Index zero has no known successor.
            extra = []
            for count, successors in transitions:
                hits = successors[key]
                extra.extend([count/WINDOW, hits/max(1,count), (hits+1)/(count+2)])
            extra.extend([dist[closest] == dist.min(), dist[closest]/(dist.mean()+1e-6),
                          np.mean(dist[indices])/(dist.mean()+1e-6),
                          len(set(keys))/len(keys)])
            rows.append([first == 0, first/len(keys), len(indices)/len(keys),
                         sum(i<5 for i in indices)/min(5,len(keys)),
                         sum(i<12 for i in indices)/min(12,len(keys)),
                         max(matches)/8, matches[0]/8, np.mean(matches)/8,
                         *(sum(m>=n for m in matches)/len(keys) for n in [1,2,3,5]),
                         min(1,dist[first]*10), min(1,dist[closest]*10),
                         top[first], top[closest], min(1,patch*5),
                         min(1,motion[first]*10) if first < len(motion) else 1.,
                         min(1,dist[0]*10), min(1,pending), len(history)/WINDOW,
                         min(len(groups),LIMIT)/LIMIT, xy is not None,
                         action['tool'] in IDLE, action['tool']=='sequence',
                         action['tool']=='hold_keys', action['tool']=='press_key', *extra])
            actions.append(action)
        return np.asarray(rows, dtype=np.float32), actions


def choose(rows, weights):
    """Same network as training, using only NumPy for fast inference."""
    if not len(rows):
        return -1, 1.
    x = rows
    for i, (w,b) in enumerate(weights):
        x = x @ w.T + b
        if i < len(weights)-1:
            x = np.maximum(0., x)
    logits = np.append(x[:,0], 0.)
    p = np.exp(logits-logits.max())
    best = int(p.argmax())
    return (best if best < len(rows) else -1), float(p[best]/p.sum())
