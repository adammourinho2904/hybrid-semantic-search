import hashlib,json,sqlite3,tempfile,unittest
from pathlib import Path
from scripts import qwen_remaining_support as r
from scripts import qwen_subset_support as s

ROOT=Path(__file__).resolve().parents[1]

class RemainingTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        def row(pid,cat='cs.LG',year=2014):
            return {'id':pid,'categories':cat,'title':' A  title\n','abstract':' some\nabstract ','authors':'Author','versions':[{'created':f'Wed, 1 Jan {year} 00:00:00 GMT'}]}
        self.rows=[row('1401.00001'),row('1401.00002','physics.optics'),row('0901.0001',year=2009),row('1601.00001'),row('1701.00001','physics.optics'),row('astro-ph/1401001'),row('1601.00001','physics.optics'),row('1701.00001','physics.optics cs.CL')]
        self.source=self.root/'source.jsonl';self.source.write_text('\n'.join(map(json.dumps,self.rows))+'\n')
        self.digest=s.sha256_file(self.source)
        ordered=hashlib.sha256(b'0\t1401.00001\n7\t1701.00001\n').hexdigest()
        settings={'source_sha256':self.digest,'source_rows':8,'canonical_papers':2,'ordered_ids_sha256':ordered,'categories':list(s.CATEGORIES),'first_submission_year_min':2012}
        self.reference={'settings':settings,'run_fingerprint':s.settings_hash(settings),'full_canonical_papers':6}

    def test_exact_complement_final_occurrences_and_legacy_ids(self):
        self.assertEqual(r.fingerprint_remaining_source(self.source,self.reference),self.digest)
        db,summary=r.prepare_remaining(self.source,self.digest,self.root/'work',self.reference)
        self.assertEqual(summary['canonical_papers'],4);self.assertEqual(summary['excluded_papers'],2)
        papers=s.load_chunk(db,1,10)
        self.assertEqual([p['doc_id'] for p in papers],['1401.00002','0901.0001','astro-ph/1401001','1601.00001'])
        self.assertEqual(papers[-1]['source_position'],6)
        self.assertEqual(papers[-1]['categories'],['physics.optics'])
        self.assertEqual(papers[0]['title'],'A title')
        self.assertEqual(r.prepare_remaining(self.source,self.digest,self.root/'work',self.reference)[1],summary)
        self.assertEqual(len(s.load_chunk(db,2,3)),1)

    def test_different_snapshot_or_exclusion_digest_stops_before_generation(self):
        self.source.write_text(self.source.read_text()+'\n')
        with self.assertRaises(ValueError):r.fingerprint_remaining_source(self.source,self.reference)
        bad=json.loads(json.dumps(self.reference));bad['settings']['ordered_ids_sha256']='0'*64
        bad['run_fingerprint']=s.settings_hash(bad['settings'])
        with self.assertRaisesRegex(ValueError,'Exclusion verification failed'):
            r.prepare_remaining(self.source,self.digest,self.root/'bad',bad)
        self.assertFalse(list((self.root/'bad').glob('*.sqlite3')))

    def test_completed_remaining_chunk_resume_and_order(self):
        import numpy as np
        db,_=r.prepare_remaining(self.source,self.digest,self.root/'work',self.reference)
        rows=s.load_chunk(db,1,3);settings={'embedding_dim':4,'selection':'remaining','excluded_run_fingerprint':self.reference['run_fingerprint']}
        src,dst=self.root/'saved',self.root/'resumed'
        for folder in [src,dst]:s.initialize_output(folder,settings)
        vectors=np.eye(4,dtype=np.float16)[:3]
        s.save_chunk(src,1,settings,rows,vectors,{})
        ids=[p['doc_id'] for p in rows]
        self.assertIsNotNone(s.import_completed_chunk(src,dst,1,settings,ids))
        with self.assertRaises(RuntimeError):s.verify_chunk(dst,1,settings,ids[::-1])
        with self.assertRaises(RuntimeError):s.initialize_output(dst,{**settings,'selection':'old ML subset'})

    def test_notebook_self_contained_pinned_and_dual_gpu(self):
        nb=json.loads((ROOT/'qwen3_embedding_generation_remaining_2gpu.ipynb').read_text())
        old=json.loads((ROOT/'datasets/qwen3_embeddings_ml_2012_plus/run_manifest.json').read_text())
        from scripts.create_qwen_two_gpu_notebook import ENCODER
        self.assertTrue(any(c['source']==ENCODER for c in nb['cells']))
        self.assertEqual(nb['nbformat'],4)
        for c in nb['cells']:
            if c['cell_type']!='code':continue
            self.assertIsNone(c['execution_count']);self.assertEqual(c['outputs'],[])
            self.assertNotIn('from scripts.',c['source'])
            if not c['source'].startswith('%pip'):compile(c['source'],'remaining-cell','exec')
        config=nb['cells'][4]['source']
        self.assertIn(old['settings']['model_revision'],config)
        self.assertIn(old['run_fingerprint'],config)
        self.assertIn('qwen3_embeddings_remaining',config)
        prep=nb['cells'][8]['source']
        self.assertIn('fingerprint_remaining_source',prep);self.assertNotIn('model_info',prep)

if __name__=='__main__':unittest.main()
