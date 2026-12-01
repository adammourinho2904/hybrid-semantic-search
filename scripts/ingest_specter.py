"""Verified, bounded-memory, resumable SPECTER2 ingestion into the local Qdrant server."""
import hashlib,json,sqlite3,time,uuid
from pathlib import Path
from email.utils import parsedate_to_datetime
import numpy as np
from qdrant_client import QdrantClient,models as m
from verify_specter import digest
ROOT=Path(__file__).resolve().parents[1]
COLLECTION='arxiv_specter2_full'
STATE=ROOT/'reports/qdrant_ingestion_checkpoint.json'
REPORT=ROOT/'reports/qdrant_ingestion.json'
SRC=ROOT/'datasets/specter_embeddings'
NAMESPACE=uuid.uuid5(uuid.NAMESPACE_URL,'https://arxiv.org/abs/')
def point_id(doc_id):return str(uuid.uuid5(NAMESPACE,doc_id))
def save(path,obj):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(path)
def payload(row):
 p={'doc_id':row['doc_id'],'categories':json.loads(row['categories']),'update_date':row['update_date'] + 'T00:00:00Z','source_chunk':row['chunk_idx']}
 if row['submitted_date']:
  dt=parsedate_to_datetime(row['submitted_date']);p['submitted_date']=dt.isoformat();p['submitted_year']=dt.year
 return p

def main():
 started=time.time()
 audit_path=ROOT/'reports/specter_verification.json';audit=json.loads(audit_path.read_text());assert audit['status']=='passed'
 fingerprint=digest(audit_path)
 con=sqlite3.connect(f'file:{ROOT / "datasets/papers.sqlite3"}?mode=rw',uri=True);con.row_factory=sqlite3.Row
 assert con.execute('SELECT count(*) FROM papers').fetchone()[0]==audit['unique_papers']
 print('Indexing metadata chunk positions...',flush=True)
 con.execute('CREATE INDEX IF NOT EXISTS papers_chunk_row ON papers(chunk_idx,vector_row)');con.commit()
 c=QdrantClient(host='localhost',port=6333,grpc_port=6334,prefer_grpc=True,timeout=180)
 state=json.loads(STATE.read_text()) if STATE.exists() else {'collection':COLLECTION,'audit_sha256':fingerprint,'completed_chunks':[],'uploaded_unique_papers':0}
 assert state['audit_sha256']==fingerprint and state['collection']==COLLECTION
 if not c.collection_exists(COLLECTION):
  assert not state['completed_chunks'],'Checkpoint exists but collection is missing'
  c.create_collection(COLLECTION,vectors_config=m.VectorParams(size=768,distance=m.Distance.COSINE,on_disk=True,datatype=m.Datatype.FLOAT16),
   on_disk_payload=True,hnsw_config=m.HnswConfigDiff(m=16,ef_construct=100,on_disk=True,max_indexing_threads=2),
   optimizers_config=m.OptimizersConfigDiff(indexing_threshold=0,max_optimization_threads=1,default_segment_number=4))
  for field,schema in [('doc_id',m.PayloadSchemaType.KEYWORD),('categories',m.PayloadSchemaType.KEYWORD),('submitted_year',m.PayloadSchemaType.INTEGER),('submitted_date',m.PayloadSchemaType.DATETIME),('update_date',m.PayloadSchemaType.DATETIME),('source_chunk',m.PayloadSchemaType.INTEGER)]:
   c.create_payload_index(COLLECTION,field_name=field,field_schema=schema,wait=True)
  save(STATE,state)
 else:
  assert STATE.exists(),'Existing collection is not owned by this ingestion checkpoint'
  info=c.get_collection(COLLECTION);v=info.config.params.vectors
  assert v.size==768 and v.distance==m.Distance.COSINE and v.on_disk and v.datatype==m.Datatype.FLOAT16
 for chunk in audit['chunks']:
  idx=chunk['chunk']
  if idx in state['completed_chunks']:
   print(f'Chunk {idx:02d}: checkpoint complete',flush=True);continue
  for name,sha in chunk['files'].items():assert digest(SRC/name)==sha,('Artifact changed',name)
  vectors=np.load(SRC/f'specter2_embeddings_chunk_{idx:02d}.npy',mmap_mode='r')
  ids=json.loads((SRC/f'doc_ids_chunk_{idx:02d}.json').read_text())
  cursor=con.execute('SELECT * FROM papers WHERE chunk_idx=? ORDER BY vector_row',(idx,))
  count=0;t=time.time()
  while rows:=cursor.fetchmany(512):
   for row in rows:assert ids[row['vector_row']]==row['doc_id']
   selected=np.asarray(vectors[[r['vector_row'] for r in rows]],dtype=np.float32)
   c.upload_collection(COLLECTION,vectors=selected,ids=[point_id(r['doc_id']) for r in rows],payload=[payload(r) for r in rows],batch_size=512,parallel=1,wait=True,max_retries=5)
   count+=len(rows)
  # Verify complete per-chunk membership before committing progress.
  actual=c.count(COLLECTION,count_filter=m.Filter(must=[m.FieldCondition(key='source_chunk',match=m.MatchValue(value=idx))]),exact=True).count
  assert actual==count,(idx,actual,count)
  state['completed_chunks'].append(idx);state['uploaded_unique_papers']+=count;save(STATE,state)
  print(f'Chunk {idx:02d}: {count:,} canonical points saved ({time.time()-t:.1f}s); total {state["uploaded_unique_papers"]:,}',flush=True)
 assert c.count(COLLECTION,exact=True).count==audit['unique_papers']
 print('Upload complete. Enabling disk-backed HNSW indexing...',flush=True)
 c.update_collection(COLLECTION,optimizers_config=m.OptimizersConfigDiff(indexing_threshold=20000,max_optimization_threads=1))
 # Validate retrieved vectors and deterministic paper IDs across the entire corpus.
 samples=[]
 for idx in range(65):
  row=con.execute('SELECT * FROM papers WHERE chunk_idx=? ORDER BY vector_row LIMIT 1',(idx,)).fetchone()
  hit=c.retrieve(COLLECTION,ids=[point_id(row['doc_id'])],with_vectors=True)[0]
  v=np.load(SRC/f'specter2_embeddings_chunk_{idx:02d}.npy',mmap_mode='r')[row['vector_row']].astype(np.float32);v/=np.linalg.norm(v)
  assert hit.payload['doc_id']==row['doc_id']
  cosine=float(np.dot(v,np.asarray(hit.vector))/(np.linalg.norm(hit.vector)))
  assert cosine>.9999,(idx,cosine)
  samples.append({'chunk':idx,'doc_id':row['doc_id'],'stored_vector_cosine':cosine})
 # Exact-search smoke test avoids depending on background indexing completion.
 row=con.execute('SELECT * FROM papers WHERE chunk_idx=32 ORDER BY vector_row LIMIT 1').fetchone()
 v=np.load(SRC/'specter2_embeddings_chunk_32.npy',mmap_mode='r')[row['vector_row']].astype(np.float32)
 hits=c.query_points(COLLECTION,query=v.tolist(),query_filter=m.Filter(must=[m.FieldCondition(key='source_chunk',match=m.MatchValue(value=32))]),search_params=m.SearchParams(exact=True),limit=5).points
 assert point_id(row['doc_id']) in [str(h.id) for h in hits]
 info=c.get_collection(COLLECTION)
 report={'status':'ingested_and_verified','collection':COLLECTION,'qdrant_version':c.info().version,'points_count':c.count(COLLECTION,exact=True).count,'source_vectors':audit['total_vectors'],'duplicate_occurrences_resolved':audit['duplicate_occurrences'],'duplicate_policy':audit['duplicate_policy'],'vector_size':768,'distance':'Cosine','datatype':'float16','vectors_on_disk':True,'hnsw_on_disk':True,'metadata_db':str(ROOT/'datasets/papers.sqlite3'),'audit_sha256':fingerprint,'samples':samples,'exact_search_smoke_test':'passed','indexing_status':str(info.status),'indexed_vectors_count':info.indexed_vectors_count,'elapsed_seconds':time.time()-started}
 save(REPORT,report);print(json.dumps({k:v for k,v in report.items() if k!='samples'},indent=2),flush=True)
 con.close();c.close()
if __name__=='__main__':main()
