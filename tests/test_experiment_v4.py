import sys,unittest,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from experiment_v4 import *
class Tests(unittest.TestCase):
    def test_groups(self):
        rows=[dict(conv_id=str(i),dataset='x',group_id='pair' if i<2 else str(i),human_turns=[dict(turn_index=0,text='same' if i in (1,2) else str(i))]) for i in range(20)]
        g=group_records(rows); self.assertEqual(g[0],g[2]); s=split_groups(g); self.assertEqual(s[0],s[2]); self.assertEqual(list(s),list(split_groups(g)))
    def test_holm(self): self.assertTrue(np.allclose(holm([.01,.04,.03]),[.03,.06,.06]))
    def test_metrics(self): self.assertEqual(metrics([0,1],[.1,.9])['roc_auc'],1); self.assertIsNone(metrics([0,0],[.1,.2])['roc_auc'])
    def test_labels(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'a.csv'; p.write_text('conv_id,annotator_id,authority_label,fulfillment_label\na,x,yes,complete\na,y,yes,complete\nb,x,yes,none\nb,y,no,none\n'); labels,audit=read_labels(p,['a','b']); self.assertEqual(labels,{'a':1}); self.assertEqual(audit['raw_binary_agreement'],.5)
    def test_stats(self):
        d=pd.DataFrame(dict(group=list('abcdef'),dataset=['a']*3+['b']*3,HAR=[0,.1,.2,.7,.8,.9])); self.assertEqual(len(statistics(d)['omnibus']),1)
if __name__=='__main__': unittest.main()
