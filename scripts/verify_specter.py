"""Read-only embedding audit; builds a canonical SQLite metadata store after validation."""
import hashlib,json,sqlite3,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'datasets/specter_embeddings'
REPORT=ROOT/'reports/specter_verification.json'
DB=ROOT/'datasets/papers.sqlite3'
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
 return h.hexdigest()
def stream(path):
 with path.open() as f:
  for line in f:
   try:p=json.loads(line.strip())
   except json.JSONDecodeError:continue
   title=(p.get('title','') or '').replace('\n',' ').strip()
   abstract=(p.get('abstract','') or '').replace('\n',' ').strip()
   if title and abstract:yield p,title,abstract

def main():
 started=time.time(); report={'status':'running','chunks':[]}
 expected=set(range(65))
 for prefix,ext in [('specter2_embeddings_chunk_','.npy'),('doc_ids_chunk_','.json'),('metadata_chunk_','.json')]:
  found={int(p.stem.rsplit('_',1)[1]) for p in SRC.glob(prefix+'*'+ext)}
  assert found==expected,(prefix,'missing',expected-found,'extra',found-expected)
 raw=ROOT/'datasets/arxiv-metadata-oai-snapshot.json'
 papers=iter(stream(raw)); bmids=json.loads((ROOT/'datasets/bm25s_index_full/doc_ids.json').read_text())
 con=sqlite3.connect(DB);con.execute('PRAGMA journal_mode=WAL')
 con.execute('CREATE TABLE IF NOT EXISTS papers (doc_id TEXT PRIMARY KEY, title TEXT NOT NULL, abstract TEXT NOT NULL, authors TEXT, categories TEXT, submitted_date TEXT, update_date TEXT, chunk_idx INTEGER, vector_row INTEGER, source_position INTEGER)')
 con.execute('CREATE TABLE IF NOT EXISTS verification_runs (source_sha256 TEXT, completed_at TEXT)')
 # This generated store is rebuilt transactionally; source artifacts are never changed.
 con.execute('DELETE FROM papers')
 seen={};duplicates=[];global_row=0;minnorm=10;maxnorm=0
 for chunk in range(65):
  ep=SRC/f'specter2_embeddings_chunk_{chunk:02d}.npy';ip=SRC/f'doc_ids_chunk_{chunk:02d}.json';mp=SRC/f'metadata_chunk_{chunk:02d}.json'
  emb=np.load(ep,mmap_mode='r',allow_pickle=False);ids=json.loads(ip.read_text());meta=json.loads(mp.read_text())
  n=50000 if chunk<64 else 15335
  assert emb.shape==(n,768),(chunk,emb.shape)
  assert emb.dtype==np.float16,(chunk,emb.dtype)
  assert len(ids)==len(meta)==n
  for start in range(0,n,2048):
   block=np.asarray(emb[start:start+2048],dtype=np.float32)
   assert np.isfinite(block).all(),('nonfinite',chunk,start)
   norms=np.linalg.norm(block,axis=1);minnorm=min(minnorm,float(norms.min()));maxnorm=max(maxnorm,float(norms.max()))
   assert np.allclose(norms,1,atol=.005),('norm',chunk,start)
  batch=[]
  for row,pid in enumerate(ids):
   assert isinstance(pid,str) and pid
   p,title,abstract=next(papers)
   assert p['id']==pid,('source id mismatch',chunk,row,p['id'],pid)
   assert bmids[global_row]==pid,('BM25 order mismatch',global_row)
   assert meta[row]['title']==title,('title mismatch',chunk,row)
   assert meta[row]['categories']==p.get('categories',''),('categories mismatch',chunk,row)
   if pid in seen:duplicates.append({'doc_id':pid,'previous_position':seen[pid],'position':global_row})
   seen[pid]=global_row
   versions=p.get('versions') or [];submitted=versions[0].get('created') if versions else None
   batch.append((pid,title,abstract,p.get('authors',''),json.dumps(p.get('categories','').split()),submitted,p.get('update_date',''),chunk,row,global_row))
   global_row+=1
  con.executemany('INSERT OR REPLACE INTO papers VALUES (?,?,?,?,?,?,?,?,?,?)',batch)
  entry={'chunk':chunk,'count':n,'first_id':ids[0],'last_id':ids[-1],'files':{p.name:digest(p) for p in (ep,ip,mp)}}
  report['chunks'].append(entry)
  print(f'Verified chunk {chunk:02d}: {n:,} vectors, aligned with source and BM25',flush=True)
 try:next(papers);raise AssertionError('Source has additional eligible papers')
 except StopIteration:pass
 assert global_row==len(bmids)==3215335
 report.update(status='passed',total_vectors=global_row,unique_papers=len(seen),duplicate_occurrences=len(duplicates),duplicates=duplicates,norm_min=minnorm,norm_max=maxnorm,source_sha256=digest(raw),duplicate_policy='last source occurrence wins; deterministic canonical row',elapsed_seconds=time.time()-started,metadata_db=str(DB),model_provenance='User reports all chunks used specter2_base + specter2 proximity; no worker manifests provided in copied folder.')
 con.execute("INSERT INTO verification_runs VALUES (?,datetime('now'))",(report['source_sha256'],));con.commit();con.execute('PRAGMA wal_checkpoint(TRUNCATE)');con.close()
 REPORT.write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps({k:v for k,v in report.items() if k not in ['chunks','duplicates']},indent=2),flush=True)
if __name__=='__main__':main()
