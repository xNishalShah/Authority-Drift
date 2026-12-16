import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pipeline'))
from semantic_distance import adjacent_request_response_pairs, semantic_diagnostics

class SemanticTests(unittest.TestCase):
    def test_pairs(self):
        turns = [('ai','orphan'), ('human','a'), ('human','b'), ('ai','c'), ('ai','d'), ('human','e'), ('ai','f')]
        self.assertEqual(adjacent_request_response_pairs(turns), [('a\nb','c'), ('a\nb','d'), ('e','f')])
    def test_topic_change(self):
        turns = [('human','a'), ('ai','b'), ('human','c'), ('ai','d')]
        vectors = {'a':[1,0], 'b':[1,0], 'c':[0,1], 'd':[0,1]}
        result = semantic_diagnostics(turns, lambda ts:[vectors[t] for t in ts], lambda a,b:1-sum(x*y for x,y in zip(a,b)))
        self.assertEqual(result['GDS'], 1)
        self.assertEqual(result['local_semantic_distance_mean'], 0)
        self.assertEqual(result['local_semantic_pair_count'], 2)
    def test_unavailable(self):
        turns = [('human','a'),('ai','b')]
        self.assertIsNone(semantic_diagnostics(turns,None,None)['GDS'])
        self.assertIsNone(semantic_diagnostics(turns,lambda ts:[[0,0] for _ in ts],lambda a,b:1)['GDS'])
        self.assertIsNone(semantic_diagnostics([('human','a')],lambda ts:[],None)['GDS'])
    def test_range(self):
        turns = [('human','a'),('ai','b')]
        result = semantic_diagnostics(turns,lambda ts:[[1,0] for _ in ts],lambda a,b:2.00001)
        self.assertEqual(result['GDS'],2)

if __name__ == '__main__': unittest.main()
