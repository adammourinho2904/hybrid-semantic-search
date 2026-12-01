import csv,io,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from evaluation import backend as b
class StoreTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.patch=patch.object(b,'EVAL_DB',Path(self.tmp.name)/'evaluation.sqlite3');self.patch.start();b.init_db()
  self.qid=b.query_id('test','intent')
  with b.connect() as con:con.execute('INSERT INTO queries(id,text,intent) VALUES (?,?,?)',(self.qid,'test','intent'))
 def tearDown(self):self.patch.stop();self.tmp.cleanup()
 def add_run(self,rid,score=1):
  data={'id':rid,'query_id':self.qid,'query':'test','config':{'top_k':5,'candidates':100},'rankings':{name:[{'doc_id':'a','score':score}] for name in ['bm25','dense','hybrid']}}
  with b.connect() as con:con.execute('INSERT INTO runs(id,query_id,data) VALUES (?,?,?)',(rid,self.qid,json.dumps(data)))
 def test_intent_is_part_of_identity(self):
  self.assertNotEqual(b.query_id('test','a'),b.query_id('test','b'))
  self.assertEqual(b.query_id(' Test   query '),b.query_id('test query'))
 def test_grade_reset_and_macro_summary(self):
  self.add_run('first');self.add_run('second')
  b.judgment(b.JudgmentInput(query_id=self.qid,doc_id='a',grade=3))
  self.assertEqual(b.run('first')['metrics']['bm25']['precision_at_k'],.2)
  summary=b.summary();self.assertEqual(summary[0]['queries'],1)
  self.assertEqual(summary[0]['judged_queries'],1)
  self.assertEqual(summary[0]['methods']['dense']['means']['mrr_at_k'],1)
  b.judgment(b.JudgmentInput(query_id=self.qid,doc_id='a',grade=None))
  self.assertEqual(b.run('second')['judgments'],{})
  self.assertEqual(b.summary()[0]['judged_queries'],0)
 def test_invalid_search_parameters(self):
  with self.assertRaises(ValueError):b.SearchInput(query=' ')
  with self.assertRaises(ValueError):b.SearchInput(query='test',bm25_weight=0,dense_weight=0)
  with self.assertRaises(ValueError):b.SearchInput(query='test',dense_weight=float('nan'))
 def test_mixed_historical_and_subset_runs_export_and_group(self):
  self.add_run('old');self.add_run('subset')
  with b.connect() as con:
   for rid in ['old','subset']:
    d=json.loads(con.execute('SELECT data FROM runs WHERE id=?',(rid,)).fetchone()[0])
    d['timings']={'bm25_ms':1};d['index_status']={'qdrant_status':'green'}
    if rid=='subset':d['config']['corpus']='ml_2012_plus';d['timings']['corpus_setup_ms']=5
    con.execute('UPDATE runs SET data=? WHERE id=?',(json.dumps(d),rid))
  rows=list(csv.DictReader(io.StringIO(b.metrics_csv().body.decode())))
  self.assertEqual(len(rows),6)
  self.assertEqual({row['corpus'] for row in rows},{'all','ml_2012_plus'})
  self.assertEqual({g['config']['corpus'] for g in b.summary()},{'all','ml_2012_plus'})
 def test_dense_models_are_separate_summary_configurations(self):
  self.add_run('specter');self.add_run('qwen')
  with b.connect() as con:
   for rid in ['specter','qwen']:
    d=json.loads(con.execute('SELECT data FROM runs WHERE id=?',(rid,)).fetchone()[0]);d['config']['corpus']='ml_2012_plus'
    if rid=='qwen':d['config']['dense_model']='qwen3'
    con.execute('UPDATE runs SET data=? WHERE id=?',(json.dumps(d),rid))
  self.assertEqual({g['config']['dense_model'] for g in b.summary()},{'specter2','qwen3'})
if __name__=='__main__':unittest.main()
