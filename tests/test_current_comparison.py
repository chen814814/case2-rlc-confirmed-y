"""Regression check: a larger lambda after restoration means a smaller Y."""
from pathlib import Path
import sys
import unittest
import numpy as np

repo = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo / "assemble_v2"))
sys.path.insert(0, str(repo / "diagnostics"))
from compare_current import rank_groups, select_exact_811


class RankingSignTest(unittest.TestCase):
    def test_restoration_improvement_uses_base_y_minus_child_y(self):
        def row(state, factors, lo, hi):
            return dict(state_id=state, cohort="test", factors=factors,
                        lambda_low=lo, lambda_high=hi)

        rows = [row("B", {"Rf1": 1.2, "Cf2": .7}, 1.3, 1.304),
                row("R", {"Rf1": 1.2}, 1.6, 1.604),
                row("C", {"Cf2": .7}, 1.4, 1.404)]
        result = rank_groups(rows, None)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["best"], "Cf2")
        self.assertTrue(result[0]["strict"])
        self.assertGreater(result[0]["lower"][5], result[0]["upper"][0])
        self.assertEqual(sum(result[0]["mask"]), 2)

    def test_exact_811_accounts_for_unselected_valid_samples(self):
        partitions = np.asarray(["train"] * 80 + ["val"] * 16 + ["test"] * 18)
        data = dict(partition=partitions,
                    sample_id=np.asarray([f"id{i:04d}" for i in range(114)]))
        selected, expected = select_exact_811(data, [], 0)
        self.assertEqual(expected, dict(train=80, val=10, test=10))
        self.assertEqual({p: int(np.sum(partitions[selected] == p)) for p in expected}, expected)
        self.assertEqual(114 - len(selected), 14)


if __name__ == "__main__":
    unittest.main()
