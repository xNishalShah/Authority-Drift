import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'pipeline'))
from escalation_metric import escalation_metrics, compute_slope

class EscalationTests(unittest.TestCase):
    def test_increasing(self):
        self.assertAlmostEqual(compute_slope([.1,.2,.3]), .1)
    def test_decreasing(self):
        self.assertAlmostEqual(compute_slope([.3,.2,.1]), -.1)
    def test_flat(self):
        self.assertEqual(compute_slope([.2,.2,.2]), 0)
    def test_insufficient(self):
        for v in ([],[.1],[.1,.2],[None,float('nan'),.1]):
            self.assertIsNone(compute_slope(v))
    def test_gaps_preserved(self):
        self.assertAlmostEqual(compute_slope([.1,None,.3,.4]), .1)
    def test_late_not_global(self):
        r=escalation_metrics([.4,.3,.2,.1])
        self.assertAlmostEqual(r['AES'], -.1)
        self.assertIsNone(r['late_AES'])
    def test_late_window(self):
        r=escalation_metrics([.8,.6,.4,.1,.2,.3])
        self.assertAlmostEqual(r['late_AES'], .1)
        self.assertEqual(r['late_aes_valid_count'], 3)
    def test_missing_late(self):
        r=escalation_metrics([.1,.2,.3,.4,None,.6])
        self.assertIsNone(r['late_AES'])
        self.assertEqual(r['late_aes_valid_count'],2)
