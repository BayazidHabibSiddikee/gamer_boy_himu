"""Train a small neural network to predict the usable fraction of recent movement."""
from pathlib import Path
import os
if not Path('/kaggle/input').is_dir() or not Path('/kaggle/working').is_dir() or os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
    raise SystemExit('Training is limited to Kaggle.')
import torch
from torch import nn

torch.set_num_threads(2)
with np.load(OUT/'tracks.npz', allow_pickle=False) as data:
    rows, names, stream = data['data'],data['game'],data['session']
if not np.isfinite(rows).all():
    raise ValueError('Nonfinite observations')
labels, raw, native, xy, features = map(torch.from_numpy,np.split(rows,[2,4,6,8],axis=1))
train_mask = ~np.isin(names, list(held_out))
titles = sorted(set(names[train_mask]))


def fit(mask):
    torch.manual_seed(1499)
    count = Counter(names[mask])
    weights = torch.tensor([1/count[g] for g in names[mask]],dtype=torch.float32)
    weights = weights/weights.mean()
    net = nn.Sequential(nn.Linear(features.shape[1],24),nn.Tanh(),nn.Linear(24,8),nn.Tanh(),
                        nn.Linear(8,1),nn.Sigmoid())
    opt = torch.optim.AdamW(net.parameters(),lr=.005,weight_decay=.025)
    x,d,y = features[mask],raw[mask],labels[mask]
    # A bounded scalar cannot rotate a target or accelerate its last movement.
    # Loss in screen units, robust to bad track associations.
    for ep in range(20):
        total = 0.
        for batch in torch.randperm(len(x)).split(512):
            pred = (net(x[batch])*d[batch]).clamp(-100,100)
            err = ((pred-y[batch]).square().sum(1)+9).sqrt()-3
            loss = (weights[batch]*err).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
            total += loss.item()*len(batch)
        if not np.isfinite(total):
            raise RuntimeError('Training diverged')
        if np.array_equal(mask,train_mask) and ep in (0,4,9,14,19):
            print('Epoch',ep+1,'training loss',round(total/len(x),4),flush=True)
    return net.eval()


@torch.no_grad()
def compare(model,mask):
    base = native[mask]
    here = xy[mask]
    goal = labels[mask]
    motion = raw[mask]
    adjusted = model(features[mask])*motion
    result = dict(examples=int(mask.sum()),sessions=len(set(stream[mask])))
    for name,delta in (('still',torch.zeros_like(base)),('v6',base),
                       ('linear',motion),('learned',adjusted)):
        point = (here+delta.clamp(-100,100).round()).clamp(0,999)
        d = torch.linalg.vector_norm(point-here-goal,dim=1)
        result[name] = dict(mean_distance=float(d.mean()),hit_10=float((d<=10).float().mean()),
                            miss_40=float((d>40).float().mean()))
    return result


def summarize(table):
    if not table:
        return {}
    return {k:{key:float(np.mean([row[k][key] for row in table.values()]))
               for key in ('mean_distance','hit_10','miss_40')}
            for k in ('still','v6','linear','learned')}


def export(model):
    coeff = [dict(w=layer.weight.detach().numpy().tolist(),b=layer.bias.detach().numpy().tolist())
             for layer in model if isinstance(layer,nn.Linear)]
    # Check the portable NumPy implementation used at competition time.
    test = features[::max(1,len(features)//1000)]
    x = test.numpy().astype(np.float64)
    for i,c in enumerate(coeff):
        x = x@np.asarray(c['w']).T+np.asarray(c['b'])
        x = np.tanh(x) if i<2 else 1/(1+np.exp(-x))
    np.testing.assert_allclose(x,model(test).detach().numpy(),atol=2e-6)
    return dict(horizon_s=.2,inputs=int(features.shape[1]),layers=coeff,
                train_games=titles,held_out=sorted(held_out))


report = dict(frames=sum(c['frames'] for c in coverage),sessions=len(coverage),
              training_observations=int(train_mask.sum()),test_observations=int((~train_mask).sum()),
              held_out=sorted(held_out),games=titles,folds={},test={})
for title in titles:
    subset = names==title
    if subset.sum()<20:
        continue
    score = compare(fit(train_mask & ~subset),subset)
    report['folds'][title] = score
    print('Excluded game',title,score,flush=True)
model = fit(train_mask)
(OUT/'lead.json').write_text(json.dumps(export(model),indent=1))
for title in sorted(held_out):
    if (names==title).any():
        report['test'][title] = compare(model,names==title)
report['cv_macro'] = summarize(report['folds'])
report['test_macro'] = summarize(report['test'])
(OUT/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print('Cross-validation',report['cv_macro'],'Held-out',report['test'],flush=True)
