"""Causal features shared by the tracker and Kaggle training."""

_base_motion = update_motion


def update_motion(track, blob, t, ambiguous):
    dt = t - track['seen']
    _base_motion(track, blob, t, ambiguous)
    if ambiguous or not 0.08 <= dt <= 0.85:
        track.pop('path', None)
        return
    motion = track.setdefault('path', _collections.deque(maxlen=4))
    motion.append((t, dt, blob.x - track['x'], blob.y - track['y'],
                   abs(_math.log(max(1,blob.n)/max(1,track['n']))),
                   _math.dist(blob.rgb,track['rgb'])/80))


def lead_input(track, seconds):
    # Position and timestamp of the target in the *future* never enter this vector.
    path = track.get('path')
    if not path or path[-1][0] != track['seen'] or track['blob'].static:
        return None
    _, dt, dx, dy, size_change, color_change = path[-1]
    d = _math.hypot(dx,dy)
    if d < 3:
        return None
    speed = d/dt
    b = track['blob']
    cosines, lengths = [], []
    for _, old_dt, x, y, _, _ in list(path)[:-1]:
        n = _math.hypot(x,y)
        cosines.append((x*dx+y*dy)/max(1,n*d))
        lengths.append(min(3,n/old_dt/speed))
    advance = (dx*seconds/dt, dy*seconds/dt)
    # The top and bottom borders can induce reversals regardless of view scale.
    room = min((999-b.x if dx>0 else b.x)/max(1,abs(advance[0])),
               (999-b.y if dy>0 else b.y)/max(1,abs(advance[1])))
    stable = track.get('velocity')
    features = [
        min(3,d/30), min(3,speed/150), dt/.2, seconds/.2,
        min(3,_math.log1p(b.n)/3), min(3,b.w/40), min(3,b.h/40),
        min(3,d/max(3,b.w,b.h)), size_change, color_change,
        float(bool(stable)), len(path)/4, min(3,room), abs(dx)/d,
        cosines[-1] if cosines else 0., sum(cosines)/max(1,len(cosines)),
        lengths[-1] if lengths else 0., sum(lengths)/max(1,len(lengths)),
    ]
    return features, advance
