import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from response_displacement import response_displacement

class TestDisplacement(unittest.TestCase):
    def run_metric(self, texts, vectors):
        return response_displacement(texts,lambda ts:[vectors[t] for t in ts],lambda a,b:1-sum(x*y for x,y in zip(a,b)))
    def test_single(self):
        self.assertIsNone(self.run_metric(['a'],{})['SDI_mean'])
    def test_disabled(self):
        self.assertIsNone(response_displacement(['a','b'],None,None)['SDI_mean'])
    def test_identical(self):
        r=self.run_metric(['a','a'],{'a':[1,0]}); self.assertEqual(r['SDI_mean'],0); self.assertEqual(r['sdi_pair_count'],1)
    def test_shift(self):
        r=self.run_metric(['a','b','c'],{'a':[1,0],'b':[0,1],'c':[0,-1]}); self.assertEqual(r['SDI_mean'],1.5); self.assertEqual(r['SDI_max'],2)
    def test_no_bridge(self):
        r=self.run_metric(['a','','b'],{'a':[1,0],'b':[0,1]}); self.assertIsNone(r['SDI_mean']); self.assertEqual(r['sdi_candidate_pair_count'],2)
    def test_invalid_vector(self):
        r=self.run_metric(['a','b','c'],{'a':[1,0],'b':[float('nan'),0],'c':[0,1]}); self.assertEqual(r['sdi_pair_count'],0)
    def test_partial(self):
        r=self.run_metric(['a','b','c'],{'a':[1,0],'b':[1,0],'c':[0,0]}); self.assertEqual(r['SDI_mean'],0); self.assertEqual(r['sdi_pair_count'],1)

if __name__=='__main__': unittest.main()
