import json
from pathlib import Path
import tempfile
import unittest

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from parallel_campaign import inspect_result, relocate, select_states, refresh_labels, read


class ParallelCampaignTests(unittest.TestCase):
    def test_selection_skips_pilot_and_existing_outcomes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'code' / 'data').mkdir(parents=True)
            (root / 'results' / 'outcomes').mkdir(parents=True)
            (root / 'code' / 'data' / 'candidates.json').write_text(json.dumps({
                'schema': 'hwc_candidate_pool_v2',
                'candidates': [{'id': x} for x in ('N0001', 'V0001', 'V0002', 'V0003')]}))
            (root / 'results' / 'outcomes' / 'V0001.json').write_text('{}')
            self.assertEqual(select_states(root, 2), ['V0002', 'V0003'])

    def test_selection_skips_prior_staged_batches(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / 'v2'
            (root / 'code' / 'data').mkdir(parents=True)
            (root / 'results' / 'outcomes').mkdir(parents=True)
            staged = base / 'parallel_campaign' / 'prior'
            staged.mkdir(parents=True)
            (staged / 'batch.json').write_text(json.dumps({
                'status': 'WORKERS_DONE', 'allocations': [['V0500']]}))
            (root / 'code' / 'data' / 'candidates.json').write_text(json.dumps({
                'schema': 'hwc_candidate_pool_v2',
                'candidates': [{'id': x} for x in ('N0001', 'V0500', 'V0501')]}))
            self.assertEqual(select_states(root, 2, 'V0500'), ['V0501'])

    def test_relocate_nested_audit_paths_only(self):
        old = Path('/old/worker/v2')
        new = Path('/new/v2')
        value = {'observation_paths': ['/old/worker/v2/results/raw/A.mat'],
                 'sources': [{'path': '/old/worker/v2/results/raw/B.mat'}],
                 'note': '/old/worker/v20/other.mat'}
        mapped = relocate(value, old, new)
        self.assertEqual(mapped['observation_paths'], ['/new/v2/results/raw/A.mat'])
        self.assertEqual(mapped['sources'][0]['path'], '/new/v2/results/raw/B.mat')
        self.assertEqual(mapped['note'], value['note'])

    def test_incomplete_confirmed_candidate_cannot_merge(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'results' / 'outcomes').mkdir(parents=True)
            (root / 'results' / 'raw').mkdir(parents=True)
            (root / 'results' / 'outcomes' / 'V0001.json').write_text(json.dumps({
                'state_id': 'V0001', 'status': 'confirmed', 'observation_paths': [],
                'endpoint_paths': [], 'Y': 1.0, 'lambda_low': 1.0, 'lambda_high': 1.01}))
            with self.assertRaisesRegex(ValueError, 'Missing raw records'):
                inspect_result(root, 'V0001')

    def test_label_refresh_includes_existing_pilot(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'code' / 'data').mkdir(parents=True)
            (root / 'results' / 'outcomes').mkdir(parents=True)
            (root / 'code' / 'data' / 'old_confirmed_24.json').write_text(json.dumps([{
                'physical_hash': 'original', 'protocol_key': 'ramp_2ms',
                'lambda_low': 1, 'lambda_high': 1.1, 'Y': 1}]))
            for state in ('N0001', 'V0001'):
                (root / 'results' / 'outcomes' / (state + '.json')).write_text(json.dumps({
                    'status': 'confirmed', 'state_id': state, 'protocol_key': 'ramp_2ms',
                    'lambda_low': 1, 'lambda_high': 1.1, 'Y': 1,
                    'observation_paths': ['a.mat', 'b.mat']}))
            refresh_labels(root)
            self.assertEqual(len((root / 'results' / 'confirmed_new.csv').read_text().splitlines()), 3)
            self.assertEqual(len((root / 'results' / 'confirmed_combined.csv').read_text().splitlines()), 4)


if __name__ == '__main__':
    unittest.main()
