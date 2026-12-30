"""Use the same 23-game inventory for notebook generation and joint reporting."""
import csv
import json
from math import ceil
from pathlib import Path


SEEDS = (5501, 5801)
SECONDS = 120


def jam_plan():
    docs = Path(__file__).resolve().parents[2]/'docs'
    with (docs/'gga-collection.csv').open() as stream:
        games = sorted(row['game_key'] for row in csv.DictReader(stream)
                       if row['assignment']=='06 external reserve')
    rows = json.loads((docs/'gga-jam-calibration-v1.json').read_text())
    if (len(games)!=23 or len(set(games))!=23 or
            sorted(row['game'] for row in rows)!=games):
        raise ValueError('Mismatched Open Jam inventory and calibration')
    scales, limits = {}, {}
    for row in rows:
        game = row['game']
        scales[game] = dict(idle=row['pack_idle'],reference=row['reference'])
        # Use the slower of the final two measurements, extrapolating short
        # episodes to a full two minutes. Allow 30% variation and 140 seconds
        # for setup, browser shutdown and other harness overhead.
        latest = row['attempts'][-2:]
        if [r['policy'] for r in latest] != ['idle','random']:
            raise ValueError(f'Missing calibration for {game}')
        wall = max(r['wall']*SECONDS/r['elapsed'] for r in latest)
        limits[game] = 60*ceil((140+1.3*wall)/60)
    return games, scales, limits


if __name__=='__main__':
    import argparse
    from jam_report import write_jam_report

    parser = argparse.ArgumentParser(description='Merge complete Open Jam episode files.')
    parser.add_argument('episodes',type=Path,nargs=2,help='Two episodes.json files in seed order')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    games, scales, limits = jam_plan()
    records = []
    for path,seed in zip(args.episodes,SEEDS):
        batch = json.loads(path.read_text())
        if {row['seed'] for row in batch}!={seed}:
            parser.error(f'{path} must contain only seed {seed}')
        records.extend(batch)
    args.output.mkdir(parents=True,exist_ok=True)
    write_jam_report(records,('v6','v3'),games,SEEDS,SECONDS,scales,args.output)
