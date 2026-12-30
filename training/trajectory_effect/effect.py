"""Kaggle CPU only. Forecast gains using past inputs and visual changes."""
from pathlib import Path
import os
import json

ROOT = Path('/kaggle/input')
OUT = Path('/kaggle/working')
if not ROOT.is_dir() or not OUT.is_dir():
    raise SystemExit('Run in the private Kaggle CPU notebook.')
for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[var] = '1'

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

root, = [p.parent for p in ROOT.rglob('dataset_summary.json')]
df = pd.read_parquet(root/'transitions.parquet')
sessions = pd.read_parquet(root/'sessions.parquet')
assert len(df) == 91441 and len(sessions) == sessions.session_id.nunique() == 120
assert df.groupby('session_id').size().to_dict() == sessions.set_index('session_id').num_transitions.to_dict()
assert not df.duplicated(['session_id','step_idx']).any()
print('Loaded', len(df), 'transitions across',len(sessions),'sessions',flush=True)
tools = sorted(df.action_tool.unique())
features = []
for width in (5,25,75):
    features.extend(f'{width}_{k}' for k in ['motion','area','peak','still','diversity','switch','refused',*tools])
records = []
for name,group in df.groupby('session_id'):
    g = group.sort_values('step_idx')
    assert g.game_id.nunique()==1
    t = g.elapsed_s_t.to_numpy()
    end = g.elapsed_s_t1.to_numpy()
    if np.any(np.diff(t)<=0) or np.any(end<t):
        raise ValueError(name)
    rewards = g.delta_score.to_numpy()
    motion = g.frame_diff_l1.to_numpy()
    area = g.frame_diff_pct_changed.to_numpy()
    static = g.is_static_transition.to_numpy(dtype=float)
    refused = (~g.action_ok.astype(bool)).to_numpy(dtype=float)
    commands = (g.action_tool + ' ' + g.action_params_json.fillna('')).to_numpy()
    actions = pd.get_dummies(g.action_tool).reindex(columns=tools,fill_value=0).to_numpy(dtype=float)
    # Sample disjoint five-second target windows. Only completed actions
    # and their screen changes are available at each prediction time.
    next_time = 0
    for i in range(75,len(g)):
        if t[i] < next_time-1e-6:
            continue
        j = np.searchsorted(end,t[i]+5-1e-6)
        if j>=len(g):
            break
        if end[i-1]>t[i]+1e-6 or end[j]>t[i]+5.25 or not np.isfinite(rewards[i:j+1]).all():
            continue
        row = []
        for width in (5,25,75):
            sl = slice(i-width,i)
            a = commands[sl]
            row.extend([motion[sl].mean(),area[sl].mean(),motion[sl].max(),static[sl].mean(),
                        len(set(a))/width,(a[1:]!=a[:-1]).mean(),refused[sl].mean(),*actions[sl].mean(axis=0)])
        records.append((name,g.game_id.iloc[0],int(np.any(rewards[i:j+1]>0)),row))
        next_time = end[j]
sid,game,y,x = map(np.asarray,zip(*records))
assert len(set(sid))==120 and len(set(game))==4 and np.isfinite(x).all()
print('Usable windows',len(y),'gains',int(y.sum()),flush=True)

def fit(mask):
    n = pd.Series(game[mask]).value_counts()
    w = np.array([1/n[g] for g in game[mask]])
    clf = HistGradientBoostingClassifier(max_iter=90,max_leaf_nodes=9,min_samples_leaf=35,
        learning_rate=.06,l2_regularization=2,early_stopping=False,random_state=307)
    return clf.fit(x[mask],y[mask],sample_weight=w/w.mean())

def rank_fit(mask):
    # Match positive and negative windows within one session. Weight games
    # equally, then sessions equally, regardless of how many pairs they have.
    scale = StandardScaler().fit(np.log1p(100*x[mask]))
    z = scale.transform(np.log1p(100*x))
    pairs, weights = [], []
    for title in sorted(set(game[mask])):
        groups = []
        for session in sorted(set(sid[mask & (game==title)])):
            ix = mask & (sid==session)
            pos, neg = z[ix & (y==1)],z[ix & (y==0)]
            if len(pos) and len(neg):
                groups.append((pos[:,None,:]-neg).reshape(-1,z.shape[1]))
        for group in groups:
            pairs.append(group)
            weights.extend([1/(len(groups)*len(group))]*len(group))
    delta = np.vstack(pairs)
    labels = np.r_[np.ones(len(delta)),np.zeros(len(delta))]
    ranker = LogisticRegression(C=1,fit_intercept=False,max_iter=500)
    ranker.fit(np.vstack((delta,-delta)),labels,sample_weight=np.tile(weights,2))
    return scale,ranker

report = dict(transitions=len(df),sessions=len(sessions),windows=len(y),gains=int(y.sum()),
              policies=df.policy_id.value_counts().to_dict(),games={})
for title in sorted(set(game)):
    test = game==title
    model = fit(~test)
    pred = model.predict_proba(x[test])[:,1]
    scaler,ranker = rank_fit(~test)
    ranked = ranker.decision_function(scaler.transform(np.log1p(100*x[test])))
    target = y[test]
    baseline = x[test,features.index('25_motion')]
    scores = []
    for session in sorted(set(sid[test])):
        ix = sid[test]==session
        if len(set(target[ix]))==2:
            scores.append([roc_auc_score(target[ix],p[ix]) for p in (pred,baseline,ranked)])
    row = dict(windows=int(test.sum()),gains=int(target.sum()),ranked_sessions=len(scores))
    if scores:
        row['model_auc'],row['motion_auc'],row['rank_auc'] = map(float,np.mean(scores,axis=0))
    report['games'][title] = row
    print(title,row,flush=True)
valid = [g for g in report['games'].values() if g['ranked_sessions']]
report['macro'] = {key:float(np.mean([g[key] for g in valid])) for key in ('model_auc','motion_auc','rank_auc')} if valid else {}
scale,ranker = rank_fit(np.ones(len(y),dtype=bool))
weights = dict(features=features,tools=tools,transform='log1p(100*x)',mean=scale.mean_.tolist(),
               scale=scale.scale_.tolist(),coef=ranker.coef_[0].tolist())
(OUT/'ranker.json').write_text(json.dumps(weights,indent=2)+'\n')
df[['session_id','game_id','policy_id','step_idx','frame_t_path','action_tool','action_params_json',
    'action_ok','delta_score','frame_diff_l1','is_static_transition']].to_parquet(OUT/'trajectory-index.parquet',index=False)
joblib.dump(dict(model=fit(np.ones(len(y),dtype=bool)),features=features,tools=tools),
            OUT/'forecast.joblib',compress=3)
(OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
print(report['macro'],flush=True)
