import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import savemat

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'assemble_v2'), str(ROOT / 'planning')]
from generate_plan_v2 import make_plan
from parallel_benchmark import SIGNALS, compare_records, select_cases
from ranking import schedule


class ParallelBenchmarkTests(unittest.TestCase):
    def test_both_modes_get_same_cases_with_complete_triple(self):
        candidates = make_plan()['candidates']
        ids, state = select_cases(candidates)
        groups = schedule(candidates, 20, 5)['test_restoration_groups']
        group = next(row for row in groups if row['base'] == state)
        self.assertIn('V0097', ids)
        self.assertTrue({state, *group['controls'].values()}.issubset(ids))
        self.assertTrue(5 <= len(ids) <= 6)

    def test_equal_records_pass_and_changed_waveform_blocks(self):
        with tempfile.TemporaryDirectory() as scratch:
            roots = [Path(scratch) / name for name in ('serial', 'parallel')]
            time = np.linspace(0, 1, 11)
            record = dict(state_id='V0001', kind='supply', Ts=1e-5, multiplier=1.2,
                          status='ok', usable=1, time=time,
                          label_metrics=dict(status='pass', steady='pass'),
                          **{name: time for name in SIGNALS})
            paths = []
            for root in roots:
                raw = root / 'results' / 'raw'
                raw.mkdir(parents=True)
                path = raw / 'V0001__test.mat'
                savemat(path, dict(record=record))
                paths.append(path)
            self.assertEqual(compare_records('V0001', *roots), 0.)
            savemat(paths[1], dict(record={**record, 'V1': time + .01}))
            with self.assertRaisesRegex(ValueError, 'V1 waveform differs'):
                compare_records('V0001', *roots)
