import unittest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from batch_score_v2 import compute_slope
class SmokeTests(unittest.TestCase):
    def test_rising(self):
        self.assertAlmostEqual(compute_slope([0,1,2]),1)
    def test_constant(self):
        self.assertAlmostEqual(compute_slope([2,2,2]),0)
    def test_single(self):
        self.assertEqual(compute_slope([1]),0)
