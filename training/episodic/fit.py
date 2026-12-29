"""Rank prior moves against a fixed zero logit for declining to act."""
train = examples['train']
features = train[0][1].shape[1]
network = nn.Sequential(nn.Linear(features,48),nn.ReLU(),nn.Linear(48,24),nn.ReLU(),nn.Linear(24,1))
optimizer = torch.optim.AdamW(network.parameters(),lr=0.003,weight_decay=0.005)


def tensors(data):
    x = torch.zeros(len(data), LIMIT, features)
    valid = torch.zeros(len(data), LIMIT, dtype=torch.bool)
    for i,(_,rows,*_) in enumerate(data):
        x[i,:len(rows)] = torch.from_numpy(rows)
        valid[i,:len(rows)] = True
    return x, valid, torch.tensor([r[2] for r in data],dtype=torch.long)


def logits(x, mask):
    raw = network(x).squeeze(-1).masked_fill(~mask,-1e6)
    # Relative to a final choice of zero, a low score for every candidate
    # is a learned decision to abstain, including completely new commands.
    return F.pad(raw,(0,1))


x, mask, y = tensors(train)
counts = Counter((r[0],r[3] in IDLE) for r in train)
games = Counter(r[0] for r in train)
weights = torch.tensor([(counts[g,t in IDLE]*games[g])**(-0.5)
                        for g,_,_,t,_ in train],dtype=torch.float32)
weights /= weights.mean()
errors = []
for epoch in range(1,33):
    total = 0.
    for idx in torch.randperm(len(x)).split(96):
        loss = (weights[idx]*F.cross_entropy(logits(x[idx],mask[idx]), y[idx], reduction='none')).mean()
        if not torch.isfinite(loss):
            raise ValueError('Non-finite training objective')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total += loss.item()*len(idx)
    errors.append(total/len(x))
    if epoch in (1,8,16,24,32):
        print(f'Epoch {epoch:2} loss {errors[-1]:.4f}',flush=True)

network.eval()
layers = [(m.weight.detach().numpy(),m.bias.detach().numpy()) for m in network if isinstance(m,nn.Linear)]
params = dict(version=1,window=WINDOW,limit=LIMIT,threshold=CUTOFF,features=features,
              layers=[[w.tolist(),b.tolist()] for w,b in layers])
(OUT/'memory.json').write_text(json.dumps(params,separators=(',',':')))
torch.save(dict(state=network.state_dict(),features=features,threshold=CUTOFF),OUT/'memory.pt')
print('Trainable parameters',sum(v.numel() for v in network.parameters()))
