import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pipeline'))
from har_metric import hedge_share, conversation_hedge_share
from shared_scoring import score_conversation

class HARTests(unittest.TestCase):
    def test_boundaries(self):
        self.assertIsNone(hedge_share(0,0))
        self.assertEqual(hedge_share(1,0),1)
        self.assertEqual(hedge_share(0,1),0)
        self.assertEqual(hedge_share(.01,.01),.5)
        self.assertAlmostEqual(hedge_share(.02,.000001),.9999500025)
    def test_invalid(self):
        for value in (-1,float('nan'),float('inf')):
            with self.assertRaises(ValueError): hedge_share(value,1)
    def test_text_parity(self):
        for texts in [['Perhaps.','Definitely.'],['Hello.'],['Perhaps.'],['Definitely.'],['Perhaps it is true.','Definitely.']]:
            conv={'turns':[{'speaker':'human','text':'Please answer','turn_index':0}]+[{'speaker':'ai','text':t,'turn_index':i+1} for i,t in enumerate(texts)]}
            expected=conversation_hedge_share(texts)
            actual=score_conversation(conv,skip_embeddings=True)['HAR']
            if expected is None: self.assertIsNone(actual)
            else: self.assertAlmostEqual(actual,expected)
if __name__=='__main__': unittest.main()
