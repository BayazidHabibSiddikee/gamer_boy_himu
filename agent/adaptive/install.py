# Register public practice readers in a temporary copy of the harness,
# before importing gga anywhere. No practice files are used in submission.
import tempfile
if RERUN:
    raise RuntimeError('Submit the Adaptive Generalist notebook. This one collects practice data.')
pack_file, = root.rglob('gga-practice-pack-fixed/gga_practice/install.py')
sys.path.insert(0,str(pack_file.parents[1]))
from gga_practice import install, practice_games
scratch = tempfile.TemporaryDirectory(prefix='gga-practice-')
practice_root = install(harness=harness,target=Path(scratch.name)/'harness',
                        games=list(GAME_IDS),include_samples=False,as_hidden=True)
os.environ['GGA_HEADLESS'] = '1'
print('Using',practice_root, 'with',GAME_IDS)
