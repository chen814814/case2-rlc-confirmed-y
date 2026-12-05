import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch, Mock
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from live_merge import inspect_gap, prevalidate
from parallel_campaign import select_states


class LiveMergeTests(unittest.TestCase):
    def test_rejected_candidate_does_not_block_confirmed_neighbor(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch) / "v2"
            (root / "code" / "data").mkdir(parents=True)
            (root / "code" / "data" / "protocol.json").write_text(json.dumps({
                "nominal": {}, "observation": {}}))
            confirm = {"status": "confirmed", "Y": .5,
                       "lambda_low": 1.998, "lambda_high": 2.002}
            rejected = {"status": "rejected", "Y": [],
                        "reason": "right_censored_no_failure_up_to_2p25"}
            audit = Mock()
            module = SimpleNamespace(FEATURE_OPTIONS={}, new_sample=audit)
            with patch.dict(sys.modules, {"assemble": module}):
                with patch("live_merge.inspect_result", side_effect=[(confirm, []), (rejected, [])]):
                    result = prevalidate([["V0001", "V0002"]], [root], root, Path(scratch))
            self.assertEqual(result["V0001"]["status"], "confirmed")
            self.assertEqual(result["V0002"]["status"], "rejected")
            audit.assert_called_once()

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
