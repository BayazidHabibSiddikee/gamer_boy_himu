"""Isolate the first key on a game whose instructions specify a number."""
rows = []
for i, seed in enumerate((4073,4199,4297)):
    for arm in (('v3','number') if i%2==0 else ('number','v3')):
        row = play('paddle_duel',seed,arm)
        rows.append(row)
        print(json.dumps(row),flush=True)
        (work/'episodes.json').write_text(json.dumps(rows,indent=2)+'\n')
        if row['error']:
            raise RuntimeError(row['error'])
