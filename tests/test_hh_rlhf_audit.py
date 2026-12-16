import sys, unittest, re
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from hh_rlhf_audit import parse_transcript
class TestParser(unittest.TestCase):
    def test_opening(self):
        raw='\n\nHuman: question\n\nAssistant: answer'
        self.assertEqual(re.split(r'\n\n(Human|Assistant):\s*',raw.strip())[1],'Assistant')
        self.assertEqual(parse_transcript(raw), [('human','question'),('ai','answer')])
    def test_multiturn(self):
        self.assertEqual(len(parse_transcript('Human: a\n\nAssistant: b\n\nHuman: c\n\nAssistant: d')),4)
    def test_crlf(self):
        self.assertEqual(parse_transcript('Human: a\r\n\r\nAssistant: b'), [('human','a'),('ai','b')])
    def test_empty(self):
        self.assertEqual(parse_transcript('Human: \n\nAssistant: b'), [('human',''),('ai','b')])
    def test_invalid(self):
        self.assertEqual(parse_transcript('garbage'),[])
    def test_inline(self):
        self.assertEqual(parse_transcript('Human: say Assistant: hello\n\nAssistant: ok')[0][1],'say Assistant: hello')
if __name__=='__main__': unittest.main()
