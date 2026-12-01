import hashlib,json,tempfile,threading,types,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from evaluation import backend as b
from evaluation import dense_encoders as e

class QwenSearchTests(unittest.TestCase):
    def test_qwen_requires_matching_corpus(self):
        with patch.object(b,'full_qwen_available',return_value=False),self.assertRaises(ValueError):b.SearchInput(query='test',dense_model='qwen3')
        p=b.SearchInput(query='test',dense_model='qwen3',corpus='ml_2012_plus')
        self.assertEqual(p.dense_model,'qwen3')
        self.assertEqual(b.SearchInput(query='test').dense_model,'specter2')

    def test_exact_instruction_last_token_and_normalization(self):
        encoder=e.QueryEncoder.__new__(e.QueryEncoder);encoder.name='qwen3'
        encoder.settings={'query_instruction':'Find papers.','query_format':'Instruct: {instruction}\nQuery:{original_query}','max_length':1024}
        observed={}
        def tokenize(text,**kwargs):
            observed.update(text=text,kwargs=kwargs)
            return {'attention_mask':torch.tensor([[0,1,1]])}
        def model(**kwargs):
            self.assertFalse(kwargs['use_cache'])
            self.assertTrue(torch.is_inference_mode_enabled())
            return types.SimpleNamespace(last_hidden_state=torch.tensor([[[99.,99.],[1.,0.],[3.,4.]]]))
        encoder.tokenizer=tokenize;encoder.model=model
        result=encoder.encode('original natural question')
        self.assertEqual(observed['text'],['Instruct: Find papers.\nQuery:original natural question'])
        self.assertEqual(observed['kwargs']['max_length'],1024)
        np.testing.assert_allclose(result,[.6,.8],rtol=1e-6)

    def test_manifest_mismatch_is_not_silently_loaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'reports').mkdir();folder=root/'datasets/qwen3_embeddings_ml_2012_plus';folder.mkdir(parents=True)
            settings={'model_id':'Qwen/Qwen3-Embedding-0.6B','model_revision':'a'*40,'embedding_dim':1024,'pooling':'last non-padding token','normalization':'L2 in float32','query_format':'Instruct: {instruction}\nQuery:{original_query}'}
            fingerprint=hashlib.sha256(json.dumps(settings,sort_keys=True,separators=(',',':')).encode()).hexdigest()
            (folder/'run_manifest.json').write_text(json.dumps({'settings':settings,'run_fingerprint':fingerprint}))
            report={'status':'ingested_and_verified','run_fingerprint':fingerprint,'settings':settings}
            (root/'reports/qwen_ingestion.json').write_text(json.dumps(report))
            with patch.object(e,'ROOT',root):
                self.assertEqual(e.qwen_settings(),settings)
                report['run_fingerprint']='wrong';(root/'reports/qwen_ingestion.json').write_text(json.dumps(report))
                with self.assertRaises(RuntimeError):e.qwen_settings()

    def test_search_routes_vector_to_correct_collection(self):
        engine=b.Engine();engine.ready=True
        engine.ids=['1201.0001'];engine.mask=np.ones(1,dtype=np.float32);engine.canonical_documents=1
        engine.bm25=types.SimpleNamespace(retrieve=lambda *a,**kw:(np.array([[0]]),np.array([[1.]])))
        engine.stemmer=None;engine.encoder=types.SimpleNamespace(provenance={'base':'test'})
        engine.ensure_encoder=lambda name:None
        engine.encode=lambda query:np.ones(1024,dtype=np.float32)
        engine.corpus_settings=lambda corpus:(engine.mask,None,{'name':'ML subset','documents':1})
        engine.status=lambda model:{'qdrant_status':'green'}
        seen={}
        def retrieve(collection,**kwargs):
            seen.update(collection=collection,kwargs=kwargs)
            return types.SimpleNamespace(points=[types.SimpleNamespace(payload={'doc_id':'1201.0001'},score=.9)])
        engine.client=types.SimpleNamespace(query_points=retrieve)
        with tempfile.TemporaryDirectory() as tmp:
            import sqlite3
            path=Path(tmp)/'papers.sqlite3'
            con=sqlite3.connect(path);con.execute('CREATE TABLE papers(doc_id,title,abstract,authors,categories,submitted_date,update_date)')
            con.execute('INSERT INTO papers VALUES (?,?,?,?,?,?,?)',('1201.0001','Title','Abstract','Author','["cs.LG"]','Sun, 1 Jan 2012 00:00:00 GMT','2012-01-01'));con.commit();con.close()
            with patch.object(b,'PAPERS_DB',path),patch.object(e,'full_qwen_available',return_value=False),patch('bm25s.tokenize',return_value=[]):
                result=engine.search(b.SearchInput(query='question',dense_model='qwen3',corpus='ml_2012_plus'))
        self.assertEqual(seen['collection'],'arxiv_qwen3_ml_2012_plus')
        self.assertEqual(len(seen['kwargs']['query']),1024)
        self.assertEqual(result['config']['dense_model'],'qwen3')
        self.assertIn('1201.0001',result['papers'])

    def test_full_collection_routing_and_all_corpus_guard(self):
        with patch.object(e,'full_qwen_available',return_value=True),patch.object(b,'full_qwen_available',return_value=True):
            self.assertEqual(e.dense_collection('qwen3'),'arxiv_qwen3_full')
            self.assertEqual(e.dense_collection('specter2'),'arxiv_specter2_full')
            self.assertEqual(b.SearchInput(query='question',dense_model='qwen3',corpus='all').corpus,'all')
        with patch.object(e,'full_qwen_available',return_value=False):
            self.assertEqual(e.dense_collection('qwen3'),'arxiv_qwen3_ml_2012_plus')

    def test_full_ingestion_receipt_requires_matching_runs_and_manifests(self):
        old=json.loads((e.ROOT/'datasets/qwen3_embeddings_ml_2012_plus/run_manifest.json').read_text())
        new=json.loads((e.ROOT/'datasets/qwen_full/run_manifest.json').read_text())
        digest=lambda x:hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'reports').mkdir()
            manifest_hashes={}
            for name,folder,data in [('ml_subset','qwen3_embeddings_ml_2012_plus',old),('remaining','qwen_full',new)]:
                target=root/'datasets'/folder;target.mkdir(parents=True)
                path=target/'run_manifest.json';path.write_text(json.dumps(data));manifest_hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest()
            (root/'reports/qwen_ingestion.json').write_text(json.dumps({'status':'ingested_and_verified',**old}))
            report={'status':'ingested_and_verified','collection':e.FULL_QWEN_COLLECTION,'points_count':3215242,'runs':{'ml_subset':old,'remaining':new},'run_fingerprint':digest({'ml_subset':old['run_fingerprint'],'remaining':new['run_fingerprint']}),'source_manifest_hashes':manifest_hashes}
            path=root/'reports/qwen_full_ingestion.json';path.write_text(json.dumps(report))
            with patch.object(e,'ROOT',root):
                self.assertTrue(e.full_qwen_available())
                report['points_count']-=1;path.write_text(json.dumps(report));self.assertFalse(e.full_qwen_available())
                report['points_count']+=1;path.write_text(json.dumps(report))
                (root/'datasets/qwen_full/run_manifest.json').write_text('{}');self.assertFalse(e.full_qwen_available())

if __name__=='__main__':unittest.main()
