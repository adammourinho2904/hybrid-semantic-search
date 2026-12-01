import math,unittest
from evaluation.metrics import evaluate,fuse
class MetricTests(unittest.TestCase):
 def test_ranked_metrics(self):
  result=evaluate(['a','b'],['a','b','c'],{'a':0,'b':3,'c':2},k=2)
  self.assertEqual(result['precision_at_k'],.5)
  self.assertEqual(result['mrr_at_k'],.5)
  self.assertEqual(result['pooled_recall_at_k'],.5)
  self.assertEqual(result['candidate_pooled_recall'],1)
  self.assertAlmostEqual(result['ndcg_at_k'],(7/math.log2(3))/(7+3/math.log2(3)))
  self.assertFalse(result['provisional'])
 def test_unjudged_not_silently_dropped(self):
  result=evaluate(['a','x'],['a','x'],{'a':3},k=2)
  self.assertEqual(result['precision_at_k'],.5)
  self.assertEqual(result['coverage_at_k'],.5)
  self.assertTrue(result['provisional'])
 def test_no_relevant_denominator(self):
  result=evaluate(['a'],['a'],{'a':0},k=5)
  self.assertIsNone(result['pooled_recall_at_k'])
  self.assertIsNone(result['ndcg_at_k'])
 def test_fusion_deduplicates_before_ranking(self):
  result=fuse([{'doc_id':'a'},{'doc_id':'a'},{'doc_id':'b'}],[{'doc_id':'b'},{'doc_id':'c'}])
  self.assertEqual([r['doc_id'] for r in result],['b','a','c'])
  self.assertAlmostEqual(result[0]['score'],1/62+1/61)
 def test_zero_weight_excludes_branch(self):
  result=fuse([{'doc_id':'a'}],[{'doc_id':'b'}],bm25_weight=0)
  self.assertEqual([r['doc_id'] for r in result],['b'])
if __name__=='__main__':unittest.main()
