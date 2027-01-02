"""Pure reporting and notebook-source checks. No agents, models or games execute."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from gym_report import report_gym

HERE = Path(__file__).resolve().parent


def sources(directory):
    folder = HERE/directory
    meta = json.loads((folder/'kernel-metadata.json').read_text())
    book = json.loads((folder/meta['code_file']).read_text())
    return [''.join(c['source']) for c in book['cells'] if c['cell_type']=='code']


class ComparisonTest(unittest.TestCase):
    def setUp(self):
        self.work = TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.rows = [dict(game=game, seed=s, arm=arm, raw=1+(arm=='b'),
                          normalized=1., first_model_s=2, first_gain_s=5,
                          opening_inputs=1,later_probes=0,replies=5,failed_calls=0,
                          p95_s=.2,error=None)
                     for game in ('one','two') for s in (7,8) for arm in ('a','b')]

    def result(self):
        return report_gym(self.rows,('a','b'),('one','two'),(7,8),120,Path(self.work.name))

    def test_distinguish_saturated_from_raw(self):
        result = self.result()
        self.assertEqual(result['raw']['pairs']['wins'],4)
        self.assertEqual(result['raw']['games']['wins'],2)
        self.assertEqual(result['normalized']['games']['ties'],2)
        self.assertEqual(result['opening']['b']['replies'],20)
        self.assertEqual(result['normalized']['mean_delta'],0.)

    def test_missing_raw_is_unresolved(self):
        self.rows[0]['raw'] = None
        result = self.result()
        self.assertEqual(result['raw']['scored'],3)
        self.assertNotIn('one',result['raw']['per_game_delta'])
        self.assertTrue(result['normalized']['complete'])

    def test_error_excludes_both_arms(self):
        self.rows[0]['error'] = 'timeout'
        result = self.result()
        self.assertFalse(result['normalized']['complete'])
        self.assertNotIn('mean_delta',result['normalized'])
        self.assertEqual(result['opening']['b']['valid'],3)
        self.assertEqual(result['opening']['a']['valid'],3)

    def test_duplicate_and_missing(self):
        self.rows.append(self.rows[0])
        with self.assertRaises(ValueError):
            self.result()
        self.rows = self.rows[:-2]
        with self.assertRaises(ValueError):
            self.result()

    def test_shared_qwen_and_solver_code(self):
        entry = sources('quick_entry')
        gym = sources('qwen_gym')
        check = sources('samples')
        self.assertEqual([s for s in entry if s in gym],entry[:11])
        self.assertEqual([s for s in entry if s in check],entry[11:19])
        self.assertTrue(any('QuickStartAgent, QwenAgent' in s for s in gym))
        for forbidden in ('scripted_agent','from solvers','gga_practice'):
            self.assertNotIn(forbidden,'\n'.join(gym))
        for forbidden in ('run_gym','games_gym.json','game.best_value'):
            self.assertNotIn(forbidden,'\n'.join(entry))


if __name__=='__main__':
    unittest.main()
