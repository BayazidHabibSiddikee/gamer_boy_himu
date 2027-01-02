# Private practice only. Register readers before importing any harness modules.
import hashlib
import tempfile

if RERUN:
    raise RuntimeError('This notebook only collects practice data.')
pack_file, = root.rglob('gga-practice-pack/gga_practice/install.py')
pack_root = pack_file.parents[1]
sys.path.insert(0,str(pack_root))
from gga_practice import install, practice_games

# Verify the practice bundle before starting a GPU model server. The reader
# hooks must refer to the exact files in this copy, including case.
readers = json.loads(pack_file.with_name('readers.json').read_text())
for game in GAME_IDS:
    spec = practice_games()[game]
    if not (pack_root/'assets'/spec['entry']).is_file() or not readers[game]['hooks']:
        raise ValueError(f'Missing game or reader for {game}')
    for hook in readers[game]['hooks']:
        asset = pack_root/'assets'/hook['path']
        if hashlib.sha256(asset.read_bytes()).hexdigest()!=hook['sha256']:
            raise ValueError(f'Score reader differs from the attached game files for {game}')

scratch = tempfile.TemporaryDirectory(prefix='gga-practice-')
practice_root = install(harness=harness,target=Path(scratch.name)/'harness',
                        games=list(GAME_IDS),include_samples=False,as_hidden=True)
os.environ['GGA_HEADLESS'] = '1'
print('Using',practice_root,'with',GAME_IDS,flush=True)
