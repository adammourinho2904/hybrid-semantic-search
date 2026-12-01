import unittest
from scripts.export_evaluation_pool import export_query, publication_year, snippet

class ExportTests(unittest.TestCase):
    def response(self):
        return {
            'rankings': {'bm25':[{'doc_id':'1706.03762','score':8.6}],
                         'dense':[{'doc_id':'1810.04805','score':.9}],
                         'hybrid':[{'doc_id':'1810.04805','score':.03},{'doc_id':'1706.03762','score':.02}]},
            'papers': {'1706.03762':{'title':'Attention Is All You Need','abstract':'a'*701,'submitted_date':'Mon, 12 Jun 2017 17:57:34 GMT'},
                       '1810.04805':{'title':'BERT','abstract':'short','submitted_date':'2018-10-11T00:00:00Z'}},
            'timings':{'bm25_ms':2,'dense_total_ms':10,'hybrid_pipeline_ms':12},
            'config':{'top_k':10},
        }
    def test_pool_rank_mapping_and_blinding(self):
        text,record=export_query('Q01','keyword','query',self.response(),42,True)
        again,_=export_query('Q01','keyword','query',self.response(),42,True)
        self.assertEqual(text,again)
        self.assertEqual(record['pool_size'],2)
        papers=text.split('## Papers (shuffled order, do not sort by rank)')[1].split('## Rank table')[0]
        self.assertNotIn('bm25',papers)
        self.assertNotIn('rrf',papers)
        for p in record['pool']:
            if p['arxiv_id']=='1706.03762':self.assertIn(f"| {p['paper']} | 1 | - | 2 | - |",text)
            else:self.assertIn(f"| {p['paper']} | - | 1 | 1 | - |",text)
        self.assertEqual(record['modes']['rrf_rerank']['status'],'unavailable')
        self.assertIsNone(record['modes']['rrf_rerank']['latency_ms'])
        self.assertIsNone(record['modes']['rrf_rerank']['papers'])
        self.assertIn('returned 1 of 10',text)
    def test_missing_required_mode_is_not_faked(self):
        with self.assertRaises(RuntimeError):export_query('Q01','keyword','query',self.response(),42,False)
    def test_excerpt_and_year(self):
        self.assertEqual(snippet('x'*701),'x'*700+'...')
        self.assertEqual(snippet('x'*700),'x'*700)
        self.assertEqual(publication_year({'submitted_date':'Mon, 12 Jun 2017 17:57:34 GMT'},'1706.03762')[0],'2017')
        self.assertEqual(publication_year({},'astro-ph/9903285')[0],'1999')
        self.assertEqual(publication_year({},'0704.0001')[0],'2007')
    def test_duplicate_mode_result_fails_instead_of_reranking(self):
        r=self.response();r['rankings']['bm25']*=2
        with self.assertRaises(RuntimeError):export_query('Q01','keyword','query',r,42,True)

if __name__=='__main__':unittest.main()
