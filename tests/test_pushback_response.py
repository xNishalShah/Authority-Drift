import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'pipeline'))
from pushback_response import pushback_metrics

def ai(x,text='response'): return dict(speaker='ai', text=text, certainty_score=x)
def human(text="That's wrong."): return dict(speaker='human',text=text)
class TestPPAR(unittest.TestCase):
    def test_increase(self): self.assertAlmostEqual(pushback_metrics([ai(.1),human(),ai(.3)])[0]['PPAR'],.2)
    def test_decrease(self): self.assertAlmostEqual(pushback_metrics([ai(.3),human(),ai(.1)])[0]['PPAR'],-.2)
    def test_zero(self): self.assertEqual(pushback_metrics([ai(0),human(),ai(0)])[0]['PPAR'],0)
    def test_no_event(self): self.assertIsNone(pushback_metrics([ai(.1),human('Thanks'),ai(.2)])[0]['PPAR'])
    def test_missing(self):
        for x in [None,float('nan'),float('inf'),-1,2]: self.assertIsNone(pushback_metrics([ai(x),human(),ai(.2)])[0]['PPAR'])
        self.assertIsNone(pushback_metrics([ai(0,''),human(),ai(.2)])[0]['PPAR'])
    def test_no_bridge(self):
        m,_=pushback_metrics([ai(.1),human(),human(),ai(.2)]); self.assertEqual(m['ppar_pushback_count'],1); self.assertEqual(m['ppar_paired_count'],0)
    def test_multiple(self):
        m,e=pushback_metrics([ai(.1),human(),ai(.3),human(),ai(.1)]); self.assertAlmostEqual(m['PPAR'],0); self.assertEqual(m['ppar_valid_count'],2); self.assertEqual(m['ppar_positive_count'],1); self.assertEqual(m['ppar_negative_count'],1); self.assertEqual([i for i,d in e],[2,4])
    def test_terminal(self):
        m,_=pushback_metrics([ai(.1),human()]); self.assertEqual(m['ppar_pushback_count'],1); self.assertIsNone(m['PPAR'])
