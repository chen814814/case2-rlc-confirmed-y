import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'planning'))
sys.path.insert(0, str(ROOT / 'assemble_v2'))
from generate_plan_v2 import make_plan, key
from assemble import restored_truth


class DesignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = make_plan()['candidates']

    def test_restoration_stays_within_split(self):
        states = {key(row['factors']): row for row in self.plan}
        self.assertEqual(len(states), 1179)
        for row in self.plan:
            for component in row['factors']:
                child = {k: v for k, v in row['factors'].items() if k != component}
                if child:
                    self.assertEqual(states[key(child)]['cohort'], row['cohort'])

    def test_early_prefix_covers_requested_physics(self):
        prefix = self.plan[:275]
        self.assertGreaterEqual(sum(len(r['factors']) == 1 for r in prefix), 35)
        self.assertGreaterEqual(sum(len(r['factors']) == 2 for r in prefix), 75)
        self.assertGreaterEqual(sum(len(r['factors']) == 3 for r in prefix), 100)
        self.assertGreaterEqual(sum(len({k[0] for k in r['factors']}) == 3
                                    for r in prefix), 40)
        self.assertEqual({r['cohort'] for r in prefix}, {'train', 'val', 'test'})

    def test_strict_winner_uses_real_restored_intervals(self):
        rows = [dict(state_id='base', factors={'Rf1': 1.2, 'Cf2': .8},
                     cohort='train', lambda_low=1.3, lambda_high=1.304),
                dict(state_id='restore_R', factors={'Cf2': .8}, cohort='train',
                     lambda_low=1.52, lambda_high=1.524),
                dict(state_id='restore_C', factors={'Rf1': 1.2}, cohort='train',
                     lambda_low=1.41, lambda_high=1.414)]
        actual = restored_truth(rows)
        self.assertEqual(actual[0]['status'], 'strict_first')
        self.assertEqual(actual[0]['best'], 'Rf1')
        rows[1]['lambda_low'] = 1.412
        self.assertEqual(restored_truth(rows)[0]['status'],
                         'overlapping_or_non_improving')


if __name__ == '__main__':
    unittest.main()
