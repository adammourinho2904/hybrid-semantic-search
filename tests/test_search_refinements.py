import json,sqlite3,tempfile,time,types,unittest
from datetime import datetime,timezone
from pathlib import Path
from unittest.mock import patch
import numpy as np
from evaluation import backend as b
from evaluation.search_options import FilterIndex,rank_by_date
from evaluation.title_lookup import TitleLookup
from evaluation.author_lookup import AuthorLookup
from evaluation.query_reformulation import QueryReformulator

class RankingTests(unittest.TestCase):
    def test_boost_formula_and_original_immutability(self):
        items=[{'doc_id':'old','score':.03},{'doc_id':'new','score':.029},{'doc_id':'missing','score':.01}]
        now=datetime(2025,1,1,tzinfo=timezone.utc)
        md={'old':{'submitted_date':'2000-01-01'},'new':{'submitted_date':now.isoformat()}}
        ranked=rank_by_date(items,md,boost=True,now=now)
        self.assertEqual(ranked[0]['doc_id'],'new');self.assertAlmostEqual(ranked[0]['recency_factor'],1.15)
        self.assertEqual(ranked[-1]['recency_factor'],1);self.assertNotIn('rrf_score',items[0])
    def test_date_order_and_missing_last(self):
        items=[{'doc_id':x,'score':1} for x in ['missing','old','new']]
        md={'old':{'submitted_date':'2000-01-01'},'new':{'submitted_date':'2025-01-01'}}
        self.assertEqual([x['doc_id'] for x in rank_by_date(items,md,'newest')],['new','old','missing'])
        self.assertEqual([x['doc_id'] for x in rank_by_date(items,md,'oldest')],['old','new','missing'])
    def test_defaults_preserve_rankings(self):
        items=[{'doc_id':'b','score':1},{'doc_id':'a','score':2}]
        self.assertEqual(rank_by_date(items,{}),items)
    def test_validation(self):
        for config in [dict(year_min=2025,year_max=2020),dict(sort='newest',recency_boost=True),dict(recency_strength=float('nan'))]:
            with self.assertRaises(ValueError):b.SearchInput(query='test',**config)

class FilterTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.db=self.root/'papers.sqlite3'
        with sqlite3.connect(self.db) as con:
            con.execute('CREATE TABLE papers(doc_id PRIMARY KEY,source_position,title,categories,submitted_date)')
            con.executemany('INSERT INTO papers VALUES (?,?,?,?,?)',[(str(i),i,'Same title',json.dumps(cats),date) for i,cats,date in [(0,['cs.LG'],'Fri, 1 Jan 2010 00:00:00 GMT'),(1,['cs.LG','cs.CL'],'Mon, 1 Jan 2024 00:00:00 GMT'),(2,['astro-ph.GA'],'Wed, 1 Jan 2025 00:00:00 GMT'),(3,['cs.CL'],None)]])
        self.filters=FilterIndex(self.db,self.root/'filters.sqlite3');self.filters.build()
        self.title=TitleLookup(self.db,self.root/'titles.sqlite3');self.title.build()
    def tearDown(self):self.tmp.cleanup()
    def test_intersection_or_categories_and_missing_dates(self):
        self.assertEqual(list(self.filters.positions('all',2020,2025,['cs.LG','cs.CL'])),[1])
        self.assertEqual(set(self.filters.positions('all',None,None,['cs.CL'])),{1,3})
        self.assertEqual(list(self.filters.positions('ml_2012_plus',None,None,[])),[1])
    def test_lookup_filters_before_limit_and_date_order(self):
        opts=dict(filter_db=self.filters.index_db,year_min=2020,year_max=None,categories=[],sort='newest')
        self.assertEqual(self.title.lookup('Same title','all',1,**opts),['2'])
        self.assertEqual(self.title.lookup('Same title','ml_2012_plus',1,**opts),['1'])
        opts.update(year_min=None,sort='oldest',categories=['cs.CL'])
        self.assertEqual(self.title.lookup('Same title','all',2,**opts),['1','3'])
    def test_both_retrievers_receive_identical_constraints(self):
        e=b.Engine();e.filters=self.filters;e.ids=['0','1','2','3'];e.mask=np.ones(4);e.canonical_documents=4
        p=b.SearchInput(query='x',year_min=2020,year_max=2025,categories=['cs.CL'])
        mask,filt,stats=e.filtered_settings(p)
        self.assertEqual(mask.tolist(),[0,1,0,0]);self.assertEqual(stats['filtered_documents'],1)
        serialized=filt.model_dump(exclude_none=True)
        self.assertEqual(serialized['must'][0]['key'],'submitted_year');self.assertEqual(serialized['must'][1]['match']['any'],['cs.CL'])
        with self.assertRaises(b.HTTPException):e.filtered_settings(b.SearchInput(query='x',categories=['invalid']))
    def test_author_filter_before_limit(self):
        raw=self.root/'raw.json'
        raw.write_text('\n'.join(json.dumps({'id':str(i),'authors_parsed':[['Smith','Alice','']]}) for i in range(4)))
        authors=AuthorLookup(self.db,raw,self.root/'authors.sqlite3');authors.build()
        opts=dict(filter_db=self.filters.index_db,year_min=2020,categories=['cs.LG'],sort='newest')
        self.assertEqual([p['doc_id'] for p in authors.lookup('Alice Smith','all',1,**opts)],['1'])

class ReformulationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.rewriter=QueryReformulator(Path(self.tmp.name)/'cache.sqlite3')
        self.rewriter.config=lambda:('test-key','gemini-3.1-flash-lite',.1)
    def tearDown(self):self.rewriter.pool.shutdown(wait=True);self.tmp.cleanup()
    def output(self,text):return json.dumps({'changed':True,'reformulated_query':text,'preserved_constraints':[]}),{'model_version':'test'}
    def test_cache_and_provenance(self):
        with patch.object(self.rewriter,'provider',return_value=self.output('parameter efficient fine tuning')) as provider:
            first=self.rewriter.reformulate('cheaper model training');second=self.rewriter.reformulate('cheaper model training')
        self.assertEqual(first['status'],'rewritten');self.assertTrue(second['cache_hit']);self.assertEqual(provider.call_count,1)
        self.assertNotIn('test-key',json.dumps(first));self.assertIn('prompt_sha256',first)
    def test_missing_key(self):
        self.rewriter.config=lambda:('','model',.1)
        with patch.object(self.rewriter,'provider') as provider:
            self.assertEqual(self.rewriter.reformulate('x')['reason'],'not_configured');provider.assert_not_called()
    def test_invalid_and_dropped_constraints_fallback(self):
        for query,value,reason in [('x',('not JSON',{}),'invalid_or_unavailable_response'),('within 8 GB',self.output('small memory'),'numeric_constraint_changed'),('without labels',self.output('supervised learning'),'negation_not_preserved')]:
            with patch.object(self.rewriter,'provider',return_value=value):
                result=self.rewriter.reformulate(query);self.assertEqual(result['reason'],reason);self.assertEqual(result['reformulated_query'],query)
    def test_timeout_returns_original(self):
        def slow(*args):time.sleep(.15);return self.output('new')
        with patch.object(self.rewriter,'provider',side_effect=slow):
            result=self.rewriter.reformulate('old');self.assertEqual(result['reason'],'timeout')
    def test_rest_key_header_and_structured_output(self):
        response=types.SimpleNamespace(__enter__=lambda s:s,__exit__=lambda *a:None)
        from contextlib import nullcontext
        body={'candidates':[{'finishReason':'STOP','content':{'parts':[{'text':self.output('new')[0]}]}}]}
        stream=types.SimpleNamespace(read=lambda n:json.dumps(body).encode())
        with patch('urllib.request.urlopen',return_value=nullcontext(stream)) as call:
            self.rewriter.provider('old','test-key','gemini-3.1-flash-lite',3)
        request=call.call_args.args[0];self.assertNotIn('test-key',request.full_url)
        self.assertEqual(request.get_header('X-goog-api-key'),'test-key')
        self.assertIn('responseJsonSchema',json.loads(request.data)['generationConfig'])


class AssistedSearchTests(unittest.TestCase):
    def setUp(self):
        from tests.test_final_phase_search import FinalPhaseSearchTests
        FinalPhaseSearchTests.setUp(self)
    def tearDown(self):
        from tests.test_final_phase_search import FinalPhaseSearchTests
        FinalPhaseSearchTests.tearDown(self)
    def test_original_baselines_and_raw_candidates_remain_unchanged(self):
        with patch('bm25s.tokenize',return_value=[]):original=self.engine.search(b.SearchInput(query='research question',recency_boost=True))
        before=json.loads(json.dumps(original))
        self.engine.encode=lambda query:np.ones(768) if query=='reformulated question' else (_ for _ in ()).throw(AssertionError('Wrong encoding query'))
        rewrite={'reformulated_query':'reformulated question','latency_ms':3,'status':'rewritten'}
        assisted=self.engine.assisted_search(original,rewrite)
        self.assertEqual(original,before)
        for key in ['bm25','dense','hybrid']:self.assertEqual(assisted['rankings'][key],before['rankings'][key])
        self.assertEqual(assisted['retrieval_candidates']['bm25'],before['retrieval_candidates']['bm25'])
        self.assertIn('assisted',assisted['rankings']);self.assertTrue(assisted['config']['ai_assisted'])
        self.assertNotEqual(assisted['id'],original['id']);self.assertFalse(self.engine.lock.locked())
    def test_endpoint_saves_separate_run_and_uses_authoritative_original(self):
        with patch.object(b,'EVAL_DB',self.history),patch.object(b,'engine',self.engine),patch('bm25s.tokenize',return_value=[]):
            b.init_db();original=b.search(b.SearchInput(query='research question'))
            rewrite={'reformulated_query':'rewritten question','latency_ms':1,'status':'rewritten'}
            with patch.object(self.engine.reformulator,'reformulate',return_value=rewrite):enhanced=b.reformulate_search(b.ReformulateInput(run_id=original['id']))
            self.assertEqual(enhanced['status'],'rewritten');self.assertEqual(enhanced['run']['original_run_id'],original['id'])
            self.assertEqual(b.run(original['id'])['rankings'],original['rankings'])
            self.assertIn('assisted',enhanced['run']['metrics'])
    def test_exact_title_skips_provider(self):
        with patch.object(b,'EVAL_DB',self.history),patch.object(b,'engine',self.engine),patch('bm25s.tokenize',return_value=[]):
            b.init_db();original=b.search(b.SearchInput(query='Exact Paper'))
            with patch.object(self.engine.reformulator,'reformulate') as provider:
                result=b.reformulate_search(b.ReformulateInput(run_id=original['id']))
            self.assertEqual(result['reason'],'exact_title_match');provider.assert_not_called()

if __name__=='__main__':unittest.main()
