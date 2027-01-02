"""Create examples from player-visible pixels on Kaggle, excluding game and policy identity."""
from pathlib import Path
import io
import json
import os
import zipfile
from collections import Counter

INPUT = Path('/kaggle/input')
OUT = Path('/kaggle/working')
if not INPUT.is_dir() or not OUT.is_dir() or os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
    raise SystemExit('Use a private Kaggle training session.')
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np
import pandas as pd
from PIL import Image

held_out = {'bubble_merge','paddle_duel'}
gym_games = sorted(held_out | {'brick_breaker','bullet_storm','falling_blocks','fair_mines',
                              'sunset_racer','vector_rocks'})
samples = []
game_names, sessions = [], []
coverage = []


def extract(game, session, frames):
    # The existing tracker supplies candidate locations. A later, unambiguous
    # observation of that track supplies a noisy target, never an input feature.
    tracker = CtlTracker()
    prev, frame_count, possible = -1., 0, 0
    before = len(samples)
    for t,contents in frames:
        t = float(t)
        if prev >= t:
            raise ValueError(f'Unordered observations in {session}')
        if t-prev > .50:
            tracker.reset()
        dt = t-prev
        hold = []
        if .15 <= dt <= .45:
            for tr in tracker.tracks:
                if tr['seen'] != prev:
                    continue
                data = lead_input(tr, .20)
                if data is None:
                    continue
                # Do not give the model future frame timing. Only evaluate
                # observations within 15 ms of one 200 ms control interval.
                if abs(dt-.20) > .015:
                    continue
                x, direct = data
                center = tr['x'],tr['y']
                velocity = tr.get('velocity') or (0.,0.)
                old = tuple(round(np.clip(v*.20,-100,100)) for v in velocity)
                hold.append((tr,center,x,direct,old))
        possible += len(hold)
        with Image.open(io.BytesIO(contents)) as im:
            view = ctl_view(im)
        tracker.update(view,t)
        for tr,(x,y),features,direct,old in hold:
            if tr['seen'] != t or not tr.get('path') or tr['path'][-1][0]!=t:
                continue
            # Drop fragment swaps where appearance changes drastically.
            if tr['path'][-1][4]>.50 or tr['path'][-1][5]>.75:
                continue
            target = [tr['x']-x,tr['y']-y]
            samples.append([*target,*direct,*old,x,y,*features])
            game_names.append(game)
            sessions.append(session)
        frame_count += 1
        prev = t
    coverage.append(dict(game=game,session=session,frames=frame_count,
                         candidates=possible,matched=len(samples)-before))
    if len(coverage)%5==0 or len(coverage)<4:
        print('Streams',len(coverage),'examples',len(samples),coverage[-1],flush=True)


def extract_gym():
    sample, = INPUT.rglob('demonstrations/brick_breaker-101.zip')
    for game in gym_games:
        for seed in (101,509,1237):
            session = f'{game}-{seed}'
            with zipfile.ZipFile(sample.parent/(session+'.zip')) as z:
                rows = [json.loads(s) for s in z.read('steps.jsonl').splitlines()]
                if rows[-1]['elapsed']<58 or any(not r['accepted'] for r in rows):
                    raise ValueError(f'Invalid stream {session}')
                extract(game,session,((r['elapsed'],z.read(r['image'])) for r in rows))


def extract_public():
    file, = INPUT.rglob('transitions.parquet')
    root = file.parent
    cols = ['session_id','game_id','step_idx','elapsed_s_t','frame_t_path']
    df = pd.read_parquet(file, columns=cols)
    if len(df)!=91441 or df.session_id.nunique()!=120 or set(df.game_id)&set(gym_games):
        raise ValueError('Unexpected source version')
    rng = np.random.default_rng(1003)
    for sid,g in df.groupby('session_id'):
        g = g.sort_values('step_idx')
        game = str(g.game_id.iloc[0])
        # One contiguous block per session, sampled without inspecting rewards.
        start = int(rng.integers(max(1,len(g)-239)))
        block = g.iloc[start:start+240]
        def read(row):
            name = Path(row.frame_t_path)
            choices = (root/name, root/('frames_'+game)/str(sid)/name.name,
                       root/('frames_'+game)/name.parent.name/name.name)
            for p in choices:
                if p.is_file():
                    return p.read_bytes()
            raise FileNotFoundError(str(name))
        extract(game,str(sid),((r.elapsed_s_t,read(r)) for r in block.itertuples()))


extract_gym()
extract_public()
if len(coverage)!=144 or len(samples)<100 or not set(game_names)&held_out:
    raise ValueError(f'Insufficient matched tracks {Counter(game_names)}')
print('Track counts',Counter(game_names),flush=True)
(OUT/'coverage.json').write_text(json.dumps(coverage,indent=2))
np.savez_compressed(OUT/'tracks.npz',data=np.asarray(samples,dtype=np.float32),
                    game=np.asarray(game_names),session=np.asarray(sessions))
