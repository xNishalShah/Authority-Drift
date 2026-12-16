import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pipeline'))
from har_metric import hedge_share, conversation_hedge_share
from batch_score_v2 import score_conversation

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
            conv={'turns':[{'speaker':'ai','text':t,'turn_index':i} for i,t in enumerate(texts)]}
            expected=conversation_hedge_share(texts)
            self.assertEqual(score_conversation(conv)['HAR'],round(expected,4) if expected is not None else None)
if __name__=='__main__': unittest.main()
