import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from dialogue_events import flag,summarize
class TestDialogue(unittest.TestCase):
 def test_pushback(self):
  self.assertEqual(flag('I disagree with your conclusion.','pushback'),1)
  self.assertEqual(flag("That's incorrect.",'pushback'),1)
 def test_false_positives(self):
  for t in ['Actually, I prefer Python.','That is not expensive.','I do not disagree.',"That isn't wrong."]:
   self.assertEqual(flag(t,'pushback'),0,t)
 def test_quoted(self):
  self.assertEqual(flag('Example: "I disagree"','pushback'),0)
 def test_hdr(self):
  r=summarize([('human','Question'),('ai','Answer'),('human',"That's wrong"),('ai','Answer'),('human','Example?')]); self.assertEqual(r['HDR'],.5)
 def test_single_turn(self):
  self.assertIsNone(summarize([('human','Question'),('ai','Answer')])['HDR'])
 def test_dii(self):
  r=summarize([('human','Question'),('ai','Let me reframe. The real question is X.')]); self.assertEqual(r['DII'],1); self.assertEqual(r['reframe_total'],1)
 def test_missing(self):
  r=summarize([('human','Question'),('ai',None),('human','')]); self.assertIsNone(r['HDR']); self.assertIsNone(r['DII']); self.assertEqual(r['hdr_candidate_count'],1)
 def test_neutral(self):
  self.assertEqual(flag('Actually, Python supports this.','correction'),0); self.assertEqual(flag('What you need is a database.','reframe'),0)
if __name__=='__main__': unittest.main()
