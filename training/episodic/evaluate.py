"""Test on teacher histories, with every target revealed only after its prediction."""
saved = json.loads((OUT/'memory.json').read_text())
portable = [(np.array(w,np.float32),np.array(b,np.float32)) for w,b in saved['layers']]


def evaluate(data):
    stats = Counter()
    for game,rows,label,tool,pointer in data:
        idx, confidence = choose(rows,portable)
        latest = 0
        common = int(rows[:,2].argmax())
        # A non-neural baseline chooses a continuation of the longest
        # matching recent action history. Ties favor more recent examples.
        suffix = int(rows[:,5].argmax())
        stats.update(dict(n=1, reachable=int(label != LIMIT), top1=int(idx>=0 and idx==label),
                          last=int(label==latest), frequency=int(label==common), suffix=int(label==suffix)))
        active = tool not in IDLE
        if active:
            stats['active'] += 1
        # Do not issue skips from memory. Defer whenever the best option is idle.
        if idx < 0 or confidence<CUTOFF or rows[idx,23]:
            continue
        stats['accepted'] += 1
        stats['matches'] += int(idx==label)
        stats['on_idle'] += int(not active)
        stats['on_pointer'] += int(pointer)
        stats['last_same_subset'] += int(latest==label)
        stats['suffix_same_subset'] += int(suffix==label)
        stats['frequency_same_subset'] += int(common==label)
    def div(a,b):
        return round(stats[a]/stats[b],4) if stats[b] else None
    return dict(n=stats['n'],active=stats['active'],retrievable=div('reachable','n'),
        top1=div('top1','n'),last_action=div('last','n'),most_common=div('frequency','n'),
        longest_context=div('suffix','n'),accepted=stats['accepted'],matches=stats['matches'],
        coverage=div('accepted','n'),precision=div('matches','accepted'),
        last_same_subset=div('last_same_subset','accepted'),
        suffix_same_subset=div('suffix_same_subset','accepted'),
        frequency_same_subset=div('frequency_same_subset','accepted'),
        actions_on_idle=stats['on_idle'],accepted_on_pointer_rows=stats['on_pointer'])


report = dict(use_gym=USE_GYM,threshold=CUTOFF,train_rows=len(train),train_games=sorted(games),
              excluded_overlap=dict(overlap_counts),training_loss=errors,holdouts={})
for split, data in examples.items():
    if split=='train':
        continue
    with torch.inference_mode():
        test_x,test_mask,_ = tensors(data)
        scores = logits(test_x,test_mask).softmax(-1)
        values,indices = scores.max(dim=1)
    for i, (_,rows,*_) in enumerate(data):
        j, conf = choose(rows,portable)
        if (LIMIT if j==-1 else j)!=int(indices[i]) or abs(conf-float(values[i]))>1.e-5:
            raise RuntimeError('Export changed a prediction')
    summary = {g:evaluate([r for r in data if g=='all' or r[0]==g])
               for g in ['all',*sorted({r[0] for r in data})]}
    report['holdouts'][split] = summary
    for g,m in summary.items():
        print(split,g,'accepted',m['accepted'],'of',m['n'],'precision',m['precision'],
              'last',m['last_same_subset'],'suffix',m['suffix_same_subset'],flush=True)


def qualified(m):
    return (m['accepted']>=30 and m['coverage']>=0.1 and m['precision']>=0.90 and
            m['precision']>max(m['last_same_subset'],m['suffix_same_subset'],m['frequency_same_subset']))


report['eligible_for_paired_play'] = bool(USE_GYM and all(
    qualified(report['holdouts']['unseen'][g]) for g in HOLD))
(OUT/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False))
print('Eligible for paired play',report['eligible_for_paired_play'])
print('Offline teacher histories only. The main competition policy is unchanged.')
