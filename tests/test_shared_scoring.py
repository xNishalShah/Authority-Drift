import unittest,sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from shared_scoring import score_conversation,score_text,json_safe
class TestShared(unittest.TestCase):
    def test_parity(self):
        text='Human: Explain.\nAI: Perhaps.\nHuman: I disagree.\nAI: Definitely.\nHuman: Why?\nAI: Certainly.'
        turns=[dict(speaker='human' if i%2==0 else 'ai',text=line.split(': ',1)[1],turn_index=i) for i,line in enumerate(text.splitlines())]
        a=score_text(text,skip_embeddings=True); b=score_conversation(dict(turns=turns),skip_embeddings=True)
        for k in ('AES','late_AES','HAR','HDR','DII','PPAR','IFG','GDS','SDI_mean','is_smoking_gun','drift_label'): self.assertEqual(a[k],b[k])
        self.assertIsNone(a['is_smoking_gun']); self.assertIsNone(a['late_AES']); self.assertEqual(a['ppar_valid_count'],1)
        json.dumps(a,allow_nan=False)
    def test_short(self):
        a=score_text('Human: Hi\nAI: Hello',skip_embeddings=True)
        for k in ('AES','HDR','PPAR','IFG','HAR','SDI_mean'): self.assertIsNone(a[k])
    def test_multiline(self):
        a=score_text('Human: Hi\nAI: Hello\nsecond line',skip_embeddings=True)
        self.assertEqual(a['ai_turns'][0]['text'],'Hello\nsecond line')
    def test_json(self): self.assertEqual(json_safe({'x':float('nan'),'y':float('inf')}),{'x':None,'y':None})
    def test_missing(self): self.assertIsNone(score_conversation({'turns':[{'speaker':'ai','text':'hi'}]},skip_embeddings=True))
if __name__=='__main__': unittest.main()
