import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from live_merge import inspect_gap
from parallel_campaign import select_states


class LiveMergeTests(unittest.TestCase):
    def test_ahead_selection_and_gap_stop_near_live_serial_cursor(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch) / "v2"
            for sub in ("code/data", "results/outcomes", "results/raw", "runtime/rank_plans"):
                (root / sub).mkdir(parents=True)
            ids = [f"V{i:04d}" for i in range(1, 241)]
            (root / "code/data/candidates.json").write_text(json.dumps({
                "schema": "hwc_candidate_pool_v2", "candidates": [{"id": item} for item in ids]}))
            (root / "runtime/rank_plans/restoration_20_5.json").write_text(json.dumps({
                "candidate_ids": ids}))
            (root / "results/progress.json").write_text(json.dumps({
                "candidate": "V0005", "candidate_index": 5}))
            self.assertEqual(select_states(root, 2, start_ahead=120), ["V0125", "V0126"])
            self.assertEqual(select_states(root, 2, start_ahead=120, reverse=True),
                             ["V0240", "V0239"])
            self.assertEqual(select_states(root, 2, start_ahead=120, reverse=True,
                                           end_position=200), ["V0200", "V0199"])
            self.assertEqual(inspect_gap(root, ["V0125"], 80)["gaps"], {"V0125": 120})
            with self.assertRaisesRegex(ValueError, "too close"):
                inspect_gap(root, ["V0020"], 80)
            (root / "results/outcomes/V0125.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "already completed"):
                inspect_gap(root, ["V0125"], 80)


if __name__ == "__main__":
    unittest.main()
