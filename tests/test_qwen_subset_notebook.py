import ast
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from scripts import qwen_subset_support as s

ROOT=Path(__file__).resolve().parents[1]

class QwenSubsetTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        self.settings={'embedding_dim':4,'model_revision':'fixed','chunk_size':2}
        self.rows=[{'doc_id':'1201.00001','title':'A','abstract':'One'},
                   {'doc_id':'1201.00002','title':'B','abstract':'Two'}]
        self.vectors=np.eye(4,dtype=np.float32)[:2]

    def tearDown(self):
        self.temp.cleanup()

    def test_final_occurrence_and_first_submission_filter(self):
        def paper(pid,cats='cs.LG',date='Sun, 1 Jan 2012 00:00:00 GMT',title='old'):
            return dict(id=pid,categories=cats,versions=[{'created':date}],title=title,
                        abstract='Some\n text',authors='Author',update_date='2026-10-22')
        data=[paper('1201.00001'),paper('1201.00002'),
              paper('1112.00001',date='Sat, 31 Dec 2011 23:59:59 GMT'),
              paper('cs/9901001'),paper('1201.00003',cats='math.ST cs.AI'),
              paper('1201.00002',cats='math.CO'),paper('1201.00001',title='final')]
        source=self.root/'source.jsonl'
        source.write_text(''.join(json.dumps(p)+'\n' for p in data))
        staged,digest=s.stage_source(source,self.root/'work')
        self.assertEqual(digest,hashlib.sha256(source.read_bytes()).hexdigest())
        db,info=s.prepare_subset(staged,digest,self.root/'work')
        self.assertEqual(info['canonical_papers'],2)
        rows=s.load_chunk(db,1,2)
        self.assertEqual([r['doc_id'] for r in rows],['1201.00003','1201.00001'])
        self.assertEqual(rows[-1]['title'],'final')
        self.assertEqual(rows[-1]['abstract'],'Some text')
        self.assertEqual(s.load_chunk(db,2,2),[])
        self.assertEqual(s.prepare_subset(staged,digest,self.root/'work')[1],info)

    def test_save_verify_and_id_order(self):
        s.initialize_output(self.root,self.settings)
        s.save_chunk(self.root,1,self.settings,self.rows,self.vectors,{'test':True})
        result=s.verify_chunk(self.root,1,self.settings,[r['doc_id'] for r in self.rows])
        self.assertEqual(result['rows'],2)
        with self.assertRaises(RuntimeError):
            s.verify_chunk(self.root,1,self.settings,['1201.00002','1201.00001'])

    def test_configuration_change_and_corruption_rejected(self):
        s.initialize_output(self.root,self.settings)
        with self.assertRaises(RuntimeError):
            s.initialize_output(self.root,{**self.settings,'model_revision':'changed'})
        s.save_chunk(self.root,1,self.settings,self.rows,self.vectors,{})
        with s.chunk_paths(self.root,1)['embeddings'].open('ab') as f:f.write(b'corrupt')
        with self.assertRaises(RuntimeError):s.verify_chunk(self.root,1,self.settings)

    def test_incomplete_chunk_is_not_complete(self):
        s.chunk_paths(self.root,1)['ids'].write_text('[]')
        self.assertIsNone(s.verify_chunk(self.root,1,self.settings))

    def test_kaggle_resume_imports_only_verified_complete_chunk(self):
        src,dst=self.root/'input',self.root/'output'
        for folder in [src,dst]:s.initialize_output(folder,self.settings)
        s.save_chunk(src,1,self.settings,self.rows,self.vectors,{})
        record=s.import_completed_chunk(src,dst,1,self.settings,[r['doc_id'] for r in self.rows])
        self.assertEqual(record['rows'],2)
        self.assertIsNotNone(s.verify_chunk(dst,1,self.settings))
        self.assertIsNone(s.import_completed_chunk(src,dst,2,self.settings,[]))

    def test_bad_vectors_rejected(self):
        with self.assertRaises(ValueError):s.validate_vectors(np.zeros((2,4),dtype=np.float16),2,4)
        with self.assertRaises(ValueError):s.validate_vectors(np.full((2,4),np.nan,dtype=np.float16),2,4)

    def test_notebook_is_standalone_and_pooling_handles_padding(self):
        import torch
        nb=json.loads((ROOT/'qwen3_embedding_generation_ml_subset.ipynb').read_text())
        self.assertEqual(nb['nbformat'],4)
        self.assertEqual(len({c['id'] for c in nb['cells']}),len(nb['cells']))
        namespaces={'torch':torch}
        support=None
        for i,cell in enumerate(nb['cells']):
            if cell['cell_type']!='code':continue
            self.assertIsNone(cell['execution_count']);self.assertEqual(cell['outputs'],[])
            text=cell['source']
            if text.startswith('%pip'):continue
            tree=ast.parse(text)
            for node in tree.body:
                if isinstance(node,ast.FunctionDef) and node.name=='last_token_pool':
                    exec(compile(ast.Module(body=[node],type_ignores=[]),'pool','exec'),namespaces)
            if 'def prepare_subset(' in text:support=text
        self.assertEqual(support,(ROOT/'scripts/qwen_subset_support.py').read_text().strip()+'\n')
        hidden=torch.arange(12,dtype=torch.float32).reshape(2,3,2)
        pool=namespaces['last_token_pool']
        self.assertTrue(torch.equal(pool(hidden,torch.tensor([[0,1,1],[1,1,1]])),hidden[:,-1]))
        self.assertTrue(torch.equal(pool(hidden,torch.tensor([[1,1,0],[1,0,0]])),torch.stack([hidden[0,1],hidden[1,0]])))

if __name__=='__main__':unittest.main()
