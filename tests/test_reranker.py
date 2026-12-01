import unittest
from unittest.mock import patch
from evaluation.reranker import Reranker
from evaluation.backend import SearchInput

class RerankerTests(unittest.TestCase):
    def test_reranking_preserves_identity_scores_and_stable_ties(self):
        model=Reranker.__new__(Reranker)
        seen={}
        def score(query,papers):seen.update(query=query,papers=papers);return [-2,4,4]
        model.score=score
        candidates=[{'doc_id':pid,'score':s} for pid,s in [('a',.03),('b',.02),('c',.01)]]
        metadata={pid:{'title':pid,'abstract':'text'} for pid in ['a','b','c']}
        result=model.rerank('original question',candidates,metadata)
        self.assertEqual([r['doc_id'] for r in result],['b','c','a'])
        self.assertEqual(result[0]['rrf_score'],.02)
        self.assertEqual(result[0]['score'],4)
        self.assertEqual(candidates[0]['score'],.03)
        self.assertEqual(seen['query'],'original question')
        self.assertEqual(model.rerank('question',[],{}),[])
    def test_missing_metadata_is_not_silently_skipped(self):
        model=Reranker.__new__(Reranker);model.score=lambda *args:[0]
        with self.assertRaises(KeyError):model.rerank('q',[{'doc_id':'missing','score':1}],{})
    def test_research_code_is_not_exposed_by_the_live_schema(self):
        with self.assertRaises(ValueError):SearchInput(query='q',rerank=True)
        self.assertNotIn('rerank',SearchInput.model_fields)

if __name__=='__main__':unittest.main()
