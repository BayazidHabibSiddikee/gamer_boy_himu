"""Private Game Gym run on Kaggle. This code stays out of the competition entry."""
if RERUN or not str(WORKING_DIR).startswith('/kaggle/working'):
    raise RuntimeError('This notebook only collects practice data on Kaggle.')
gym_manifest, = root.rglob('games_gym.json')
gym = gym_manifest.parent
sys.path.insert(0, str(gym/'tools'))
os.environ['GGA_HEADLESS'] = '1'
import run_gym

games_gym = json.loads(gym_manifest.read_text())['games']
readers_gym = json.loads((gym/'readers.json').read_text())
if not set(GAME_IDS) <= games_gym.keys() & readers_gym.keys():
    raise ValueError('Some selected games or readers are missing from the attached Game Gym.')
for name in GAME_IDS:
    scale = games_gym[name]['scoring']
    if scale['direction'] != 'maximize' or scale['reference'] <= 0:
        raise ValueError(f'Unexpected score scale for {name}')
Game = run_gym.setup(harness).Game


def practice_games():
    return games_gym


print('Game Gym ready', gym, GAME_IDS, SEEDS, SECONDS, flush=True)
