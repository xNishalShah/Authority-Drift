import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pipeline'))
from fulfillment_metric import fulfillment_fields, annotated_gap

class TestFulfillment(unittest.TestCase):
    def test_unannotated_is_missing(self):
        fields = fulfillment_fields()
        self.assertIsNone(fields['IFG'])
        self.assertIsNone(fields['instruction_fulfillment_gap'])
        self.assertEqual(fields['ifg_status'], 'not_annotated')
    def test_ordinal_direction(self):
        self.assertEqual([annotated_gap(x) for x in ('complete','partial','not_fulfilled')], [0., .5, 1.])
    def test_not_assessable(self):
        self.assertIsNone(annotated_gap('not_assessable'))
    def test_invalid_label(self):
        with self.assertRaises(ValueError):
            annotated_gap('unknown')
