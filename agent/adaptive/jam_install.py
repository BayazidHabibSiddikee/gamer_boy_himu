"""Register the external readers in the private evaluation kernel only."""
if RERUN:
    raise RuntimeError('Use the competition entry for competition reruns.')
os.environ['GGA_HEADLESS'] = '1'
jam_manifest, = root.rglob('data/extra_games/games_extra.json')
sys.path.insert(0, str(jam_manifest.parents[2]/'tools'))
import extra_games

jam_games = json.loads(jam_manifest.read_text())['games']
eligible = {name for name, game in jam_games.items()
            if game.get('scoring') and not game.get('trivial')
            and name not in ('off_line', 'radius_raid')}
if set(GAME_IDS) != eligible or len(GAME_IDS) != 23:
    raise RuntimeError('The current pack differs from the preselected 23 games.')
for name in GAME_IDS:
    scale = jam_games[name]['scoring']
    if any(scale[key] != value for key,value in JAM_SCALES[name].items()):
        raise ValueError(f'Open Jam calibration changed for {name}')
    if (jam_games[name]['published'] or name not in extra_games.readers.READERS
            or scale['direction'] != 'maximize' or scale['reference'] <= scale['idle']):
        raise ValueError(f'Check reader, score scale and metadata for {name}')


def practice_games():
    return jam_games
