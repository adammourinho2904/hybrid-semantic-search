"""Integration contracts for title/author lookup and historical export compatibility without model downloads."""
import csv,io,json,sqlite3,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from evaluation import backend as b
from evaluation.title_lookup import TitleLookup

class FinalPhaseSearchTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();root=Path(self.tmp.name)
        self.db=root/'papers.sqlite3';self.history=root/'history.sqlite3'
        with sqlite3.connect(self.db) as con:
            con.execute('CREATE TABLE papers(doc_id TEXT PRIMARY KEY,title,abstract,authors,categories,submitted_date,update_date)')
            con.executemany('INSERT INTO papers VALUES (?,?,?,?,?,?,?)',[
                ('a','Exact Paper','Abstract A','Author','["cs.LG"]','Mon, 1 Jan 2018 00:00:00 GMT','2018-01-01'),
                ('b','Other Paper','Abstract B','Author','["cs.LG"]','Mon, 1 Jan 2018 00:00:00 GMT','2018-01-01')])
        self.patch=patch.object(b,'PAPERS_DB',self.db);self.patch.start()
        self.engine=b.Engine();self.engine.ready=True
        self.engine.titles=TitleLookup(self.db,root/'titles.sqlite3');self.engine.titles.build()
        self.engine.ids=['a','b'];self.engine.mask=np.ones(2,dtype=np.float32);self.engine.canonical_documents=2
        self.engine.stemmer=None;self.engine.bm25=types.SimpleNamespace(retrieve=lambda *a,**kw:(np.array([[1,0]]),np.array([[2.,1.]])))
        self.engine.ensure_encoder=lambda name:None;self.engine.encode=lambda query:np.ones(768)
        self.engine.encoder=types.SimpleNamespace(provenance={'base':'test'})
        self.engine.client=types.SimpleNamespace(query_points=lambda *a,**kw:types.SimpleNamespace(points=[types.SimpleNamespace(payload={'doc_id':pid},score=score) for pid,score in [('b',.9),('a',.8)]]))
        self.engine.status=lambda model:{'qdrant_status':'green'}
    def tearDown(self):self.patch.stop();self.tmp.cleanup()
    def test_title_matches_are_separate_and_do_not_promote_baselines(self):
        with patch('bm25s.tokenize',return_value=[]):
            on=self.engine.search(b.SearchInput(query='EXACT PAPER'))
            off=self.engine.search(b.SearchInput(query='EXACT PAPER',title_lookup=False))
        self.assertEqual(on['rankings'],off['rankings'])
        self.assertEqual(on['rankings']['bm25'][0]['doc_id'],'b')
        self.assertEqual(on['title_matches'],[{'doc_id':'a','match_type':'normalized_exact_title'}])
        self.assertEqual(off['title_matches'],[])
        self.assertEqual(on['papers']['a']['title'],'Exact Paper')
    def test_author_matches_are_separate_and_not_promoted(self):
        self.engine.authors=types.SimpleNamespace(lookup=lambda *a,**kw:[{'doc_id':'a','matched_authors':['Author'],'match_type':'author_name'}])
        with patch('bm25s.tokenize',return_value=[]):
            result=self.engine.search(b.SearchInput(query='Author'))
        self.assertEqual(result['rankings']['hybrid'][0]['doc_id'],'b')
        self.assertEqual(result['author_matches'][0]['doc_id'],'a')
        self.assertEqual(set(result['rankings']),{'bm25','dense','hybrid'})
        self.assertNotIn('reranker_provenance',result)
        self.assertFalse(self.engine.lock.locked())
    def test_live_schema_rejects_reranking(self):
        with self.assertRaises(ValueError):b.SearchInput(query='q',rerank=True)
        self.assertNotIn('rerank',b.SearchInput.model_fields)
    def test_combined_lookup_checks_both_and_caps_unique_papers(self):
        self.engine.authors=types.SimpleNamespace(ready=lambda:True,lookup=lambda *a,**kw:[{'doc_id':'a','matched_authors':['Exact Paper'],'match_type':'author_name'},{'doc_id':'b','matched_authors':['Exact Paper'],'match_type':'author_name'}])
        with patch.object(b,'engine',self.engine):
            combined=b.lookup('Exact Paper',mode='auto',limit=2)
            capped=b.lookup('Exact Paper',mode='auto',limit=1)
        self.assertEqual(combined['title_matches'][0]['doc_id'],'a')
        self.assertEqual([p['doc_id'] for p in combined['author_matches']],['a','b'])
        self.assertEqual(set(combined['papers']),{'a','b'})
        self.assertEqual(set(capped['papers']),{'a'})
        self.assertEqual([p['doc_id'] for p in capped['author_matches']],['a'])
    def test_title_endpoint_independent_of_vector_engine_ready(self):
        self.engine.ready=False
        with patch.object(b,'engine',self.engine):
            result=b.title_lookup('Exact Paper')
        self.assertEqual(result['ids'],['a'])
    def test_mixed_old_new_run_exports_and_reranker_summary(self):
        with patch.object(b,'EVAL_DB',self.history):
            b.init_db()
            with patch('bm25s.tokenize',return_value=[]):new=self.engine.search(b.SearchInput(query='EXACT PAPER'))
            old=json.loads(json.dumps(new));old['id']='old';old['config'].pop('author_lookup');old['timings'].pop('author_lookup_ms')
            new['id']='new';new['rankings']['reranked']=new['rankings']['hybrid'][:1];new['config']['rerank']=True
            with b.connect() as con:
                con.execute('INSERT INTO queries(id,text) VALUES (?,?)',(new['query_id'],new['query']))
                for r in [old,new]:con.execute('INSERT INTO runs(id,query_id,data) VALUES (?,?,?)',(r['id'],r['query_id'],json.dumps(r)))
            b.judgment(b.JudgmentInput(query_id=new['query_id'],doc_id='a',grade=3))
            exported=list(csv.DictReader(io.StringIO(b.metrics_csv().body.decode())))
            self.assertEqual(len(exported),7)
            self.assertTrue(any('reranked' in g['methods'] for g in b.summary()))

if __name__=='__main__':unittest.main()
