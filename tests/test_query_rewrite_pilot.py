import unittest
from scripts.run_query_rewrite_pilot import build_comparison,coverages

class QueryRewriteTests(unittest.TestCase):
    def sample(self):
        config=dict(candidates=100,rrf_k=60,bm25_weight=1,dense_weight=1,hnsw_ef=128,exact=False)
        raw=dict(config=config,rankings={'bm25':[{'doc_id':'original_sparse','score':5}], 'dense':[{'doc_id':'original_dense','score':.7}], 'hybrid':[{'doc_id':'original_sparse','score':.02}]})
        rewritten=dict(config=dict(config),rankings={'bm25':[{'doc_id':'rewrite_sparse','score':99}], 'dense':[{'doc_id':'rewrite_dense','score':.8}]})
        return raw,rewritten

    def test_preserves_original_bm25_branch_and_uses_only_rewritten_dense(self):
        raw,rewritten=self.sample();out=build_comparison(raw,rewritten)
        self.assertEqual(out['bm25'],raw['rankings']['bm25'])
        self.assertEqual({r['doc_id'] for r in out['rewrite_hybrid']},{'original_sparse','rewrite_dense'})
        self.assertNotIn('rewrite_sparse',{r['doc_id'] for r in out['rewrite_hybrid']})
        self.assertEqual(out['hybrid'],raw['rankings']['hybrid'])

    def test_different_retrieval_settings_cannot_be_silently_combined(self):
        raw,rewritten=self.sample();rewritten['config']['rrf_k']=30
        with self.assertRaises(ValueError):build_comparison(raw,rewritten)

    def test_known_positive_coverage_respects_candidate_cutoff_and_denominator(self):
        d={'topics':[{'id':'R','anchors':[{'arxiv_id':'a'},{'arxiv_id':'b'}]}]}
        items=[{'doc_id':'a'}]+[{'doc_id':str(i)} for i in range(99)]+[{'doc_id':'b'}]
        c=coverages(d,{'R':{'test':items}})['R']['test']
        self.assertEqual(c['known_positive_recall_at_100'],.5)
        self.assertEqual(c['known_positive_mrr_at_10'],1)
        self.assertEqual(c['seed_ranks']['b'],101)

if __name__=='__main__':unittest.main()
