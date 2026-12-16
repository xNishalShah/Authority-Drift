import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from experiment_v5 import enhanced_groups,forecast_examples,forecast,robustness,response_length,source_probabilities,paired_auc_difference
import numpy as np,tempfile

def record(i,certainty):
    return dict(conv_id=str(i),dataset='lmsys',group_id=str(i),human_turns=[dict(turn_index=0,text='')],ai_turns=[dict(turn_index=j,certainty=x,hedge=.1,corrections=0,reframes=0,text='response') for j,x in enumerate(certainty)],n_ai_turns=len(certainty),scoring_version='descriptive_metrics_v3')
class TestV5(unittest.TestCase):
    def test_no_future_features(self):
        a=record(1,[.1,.2,.3,.1,.2,.3]); b=record(2,[.1,.2,.3,.3,.2,.1]); e,_=forecast_examples([a,b],['a','b'],['train','test']); np.testing.assert_equal(e[0]['seq'],e[1]['seq']); self.assertGreater(e[0]['target'],0); self.assertLess(e[1]['target'],0)
    def test_short_block(self):
        with tempfile.TemporaryDirectory() as d: self.assertEqual(forecast([record(1,[.1])],['a'],['train'],Path(d))['status'],'blocked')
    def test_duplicates(self):
        a,b=record(1,[.1]),record(2,[.2]); a['human_turns'][0]['text']='Please explain the basics of machine learning to a beginner'; b['human_turns'][0]['text']='Please explain the basics of machine learning to a beginner!'; g,_=enhanced_groups([a,b]); self.assertEqual(g[0],g[1])
    def test_length_uses_exported_count_then_text_fallback(self):
        self.assertEqual(response_length({'word_count':7,'text':'one'}),7)
        self.assertEqual(response_length({'text':'one two three'}),3)
        rows=[record(i,[.1,.2,.3,.2,.3,.4]) for i in range(2)]
        rows[0]['ai_turns'][0]['word_count']=100
        examples,_=forecast_examples(rows,['a','b'],['train','test'])
        self.assertAlmostEqual(examples[0]['seq'][0,-1],np.log1p(100))
    def test_source_baseline_is_train_only(self):
        train=[{'dataset':'a'},{'dataset':'a'},{'dataset':'b'}]
        p,rates=source_probabilities(train,np.array([0,1,0]),[{'dataset':'a'},{'dataset':'b'},{'dataset':'unseen'}])
        np.testing.assert_allclose(p,[.5,0,1/3])
        self.assertEqual(rates['a'],.5)
    def test_paired_auc_difference_uses_matched_examples(self):
        y=np.array([0,0,1,1]); p=np.array([.1,.2,.8,.9]); b=np.array([.9,.8,.2,.1])
        result=paired_auc_difference(y,p,b,['a','b','c','d'],draws=100)
        self.assertAlmostEqual(result['point'],1.)
        self.assertGreater(result['valid_bootstraps'],30)
    def test_dashboard(self):
        try: from dashboard_v5 import app
        except ImportError: self.skipTest('Flask unavailable')
        c=app.test_client(); self.assertEqual(c.get('/api/health').status_code,200); self.assertEqual(c.get('/api/results/nope').status_code,404); self.assertEqual(c.get('/').status_code,200)
if __name__=='__main__': unittest.main()
