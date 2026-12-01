"""Audit Qwen chunks against canonical metadata, then ingest a separate collection."""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
from email.utils import parsedate_to_datetime
import hashlib,json,math,sqlite3,sys,time,uuid
from pathlib import Path
import numpy as np
from qdrant_client import QdrantClient,models as qm

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.qwen_subset_support import verify_chunk,settings_hash,sha256_file,document_text,json_write

SOURCE=ROOT/'datasets/qwen3_embeddings_ml_2012_plus'
COLLECTION='arxiv_qwen3_ml_2012_plus'
AUDIT=ROOT/'reports/qwen_verification.json'
STATE=ROOT/'reports/qwen_ingestion_checkpoint.json'
REPORT=ROOT/'reports/qwen_ingestion.json'
NAMESPACE=uuid.uuid5(uuid.NAMESPACE_URL,'https://arxiv.org/abs/')

def point_id(doc_id):return str(uuid.uuid5(NAMESPACE,doc_id))

def load_settings():
    manifest=json.loads((SOURCE/'run_manifest.json').read_text())
    settings=manifest['settings']
    assert manifest['run_fingerprint']==settings_hash(settings),'Run manifest fingerprint mismatch'
    assert settings['model_id']=='Qwen/Qwen3-Embedding-0.6B'
    assert len(settings['model_revision'])==40 and all(c in '0123456789abcdef' for c in settings['model_revision'])
    assert settings['embedding_dim']==1024 and settings['save_dtype']=='float16'
    assert settings['pooling']=='last non-padding token' and settings['normalization']=='L2 in float32'
    return settings

def verify():
    start=time.perf_counter();settings=load_settings()
    assert sha256_file(ROOT/'datasets/arxiv-metadata-oai-snapshot.json')==settings['source_sha256'],'Source snapshot differs'
    con=sqlite3.connect(f'file:{ROOT/"datasets/papers.sqlite3"}?mode=ro',uri=True)
    con.row_factory=sqlite3.Row
    categories=settings['categories'];marks=','.join('?' for _ in categories)
    def canonical():
        for row in con.execute(f'SELECT * FROM papers WHERE EXISTS (SELECT 1 FROM json_each(papers.categories) WHERE value IN ({marks})) ORDER BY source_position',categories):
            if parsedate_to_datetime(row['submitted_date']).year>=settings['first_submission_year_min']:
                yield row
    reference=iter(canonical());ordered_hash=hashlib.sha256();chunks=[];seen=set()
    total=math.ceil(settings['canonical_papers']/settings['chunk_size'])
    expected_files={f'chunk_{i:05d}.manifest.json' for i in range(1,total+1)}
    assert {p.name for p in SOURCE.glob('chunk_*.manifest.json')}==expected_files,'Missing/extra chunk manifests'
    clean=lambda text:' '.join(str(text or '').split())
    for index in range(1,total+1):
        record=verify_chunk(SOURCE,index,settings)
        assert record is not None
        metadata=json.loads((SOURCE/f'chunk_{index:05d}.metadata.json').read_text())
        assert len(metadata)==min(settings['chunk_size'],settings['canonical_papers']-(index-1)*settings['chunk_size'])
        for paper in metadata:
            row=next(reference)
            pid=paper['doc_id'];assert pid==row['doc_id'] and paper['source_position']==row['source_position'],(index,pid,'Canonical order differs')
            assert pid not in seen;seen.add(pid)
            assert paper['title']==clean(row['title']) and paper['abstract']==clean(row['abstract']),(pid,'Text differs')
            assert paper['authors']==row['authors'] and paper['categories']==json.loads(row['categories'])
            assert paper['submitted_date']==row['submitted_date'] and paper['update_date']==row['update_date']
            assert paper['submitted_year']==parsedate_to_datetime(row['submitted_date']).year
            assert paper['embedding_text_sha256']==hashlib.sha256(document_text(paper).encode()).hexdigest()
            ordered_hash.update(f'{row["source_position"]}\t{pid}\n'.encode())
        chunks.append(record)
        print(f'Verified chunk {index}/{total}: {len(metadata):,} rows; total {len(seen):,}',flush=True)
    assert next(reference,None) is None,'Qwen files omit eligible canonical papers'
    assert len(seen)==settings['canonical_papers']
    assert ordered_hash.hexdigest()==settings['ordered_ids_sha256']
    con.close()
    audit=dict(status='passed',settings=settings,run_fingerprint=settings_hash(settings),
               run_manifest_sha256=sha256_file(SOURCE/'run_manifest.json'),chunks=chunks,
               canonical_papers=len(seen),metadata_alignment='every row checked against canonical SQLite',
               source_sha256_verified=True,elapsed_seconds=time.perf_counter()-start,
               verified_at=datetime.now(timezone.utc).isoformat())
    json_write(AUDIT,audit)
    print('Audit passed:',len(seen),'papers.',flush=True)
    return audit

def ingest():
    started=time.perf_counter();settings=load_settings()
    audit=json.loads(AUDIT.read_text());assert audit['status']=='passed' and audit['settings']==settings
    client=QdrantClient(host='localhost',port=6333,grpc_port=6334,prefer_grpc=True,timeout=180)
    fingerprint=settings_hash(settings)
    state=json.loads(STATE.read_text()) if STATE.exists() else dict(collection=COLLECTION,run_fingerprint=fingerprint,completed_chunks=[],uploaded_papers=0)
    assert state['collection']==COLLECTION and state['run_fingerprint']==fingerprint
    if not client.collection_exists(COLLECTION):
        assert not state['completed_chunks'],'Collection missing despite progress checkpoint'
        client.create_collection(COLLECTION,vectors_config=qm.VectorParams(size=1024,distance=qm.Distance.COSINE,on_disk=True,datatype=qm.Datatype.FLOAT16),
            on_disk_payload=True,hnsw_config=qm.HnswConfigDiff(m=16,ef_construct=100,on_disk=True,max_indexing_threads=1),
            optimizers_config=qm.OptimizersConfigDiff(indexing_threshold=0,max_optimization_threads=1,default_segment_number=4))
        json_write(STATE,state)
        for field,schema in [('doc_id',qm.PayloadSchemaType.KEYWORD),('source_chunk',qm.PayloadSchemaType.INTEGER),('categories',qm.PayloadSchemaType.KEYWORD),('submitted_year',qm.PayloadSchemaType.INTEGER)]:
            client.create_payload_index(COLLECTION,field_name=field,field_schema=schema,wait=True)
    else:
        assert STATE.exists(),'Existing collection has no ingestion ownership checkpoint'
        v=client.get_collection(COLLECTION).config.params.vectors
        assert v.size==1024 and v.distance==qm.Distance.COSINE and v.datatype==qm.Datatype.FLOAT16
    for chunk in audit['chunks']:
        index=chunk['chunk_index'];rows_expected=chunk['rows']
        if index in state['completed_chunks']:
            assert client.count(COLLECTION,count_filter=qm.Filter(must=[qm.FieldCondition(key='source_chunk',match=qm.MatchValue(value=index))]),exact=True).count==rows_expected
            continue
        for info in chunk['files'].values():assert sha256_file(SOURCE/info['name'])==info['sha256'],'Artifact changed since audit'
        metadata=json.loads((SOURCE/f'chunk_{index:05d}.metadata.json').read_text())
        vectors=np.load(SOURCE/f'chunk_{index:05d}.embeddings.npy',mmap_mode='r',allow_pickle=False)
        tick=time.perf_counter()
        for start in range(0,len(metadata),256):
            rows=metadata[start:start+256]
            payload=[{k:p[k] for k in ('doc_id','categories','submitted_year','source_position')} | {'source_chunk':index,'run_fingerprint':fingerprint} for p in rows]
            client.upload_collection(COLLECTION,vectors=np.asarray(vectors[start:start+len(rows)],dtype=np.float32),
                ids=[point_id(p['doc_id']) for p in rows],payload=payload,batch_size=256,parallel=1,wait=True,max_retries=5)
        assert client.count(COLLECTION,count_filter=qm.Filter(must=[qm.FieldCondition(key='source_chunk',match=qm.MatchValue(value=index))]),exact=True).count==len(metadata)
        state['completed_chunks'].append(index);state['uploaded_papers']+=len(metadata);json_write(STATE,state)
        print(f'Uploaded chunk {index}: {len(metadata):,} papers in {time.perf_counter()-tick:.1f}s; total {state["uploaded_papers"]:,}',flush=True)
    assert client.count(COLLECTION,exact=True).count==settings['canonical_papers']
    samples=[]
    for chunk in audit['chunks']:
        index=chunk['chunk_index'];ids=json.loads((SOURCE/f'chunk_{index:05d}.ids.json').read_text())
        vector=np.load(SOURCE/f'chunk_{index:05d}.embeddings.npy',mmap_mode='r',allow_pickle=False)[0].astype(np.float32)
        stored=client.retrieve(COLLECTION,[point_id(ids[0])],with_vectors=True)[0]
        cosine=float(np.dot(vector,stored.vector)/(np.linalg.norm(vector)*np.linalg.norm(stored.vector)))
        assert stored.payload['doc_id']==ids[0] and cosine>.9999
        samples.append(dict(chunk=index,doc_id=ids[0],stored_vector_cosine=cosine))
    client.update_collection(COLLECTION,optimizers_config=qm.OptimizersConfigDiff(indexing_threshold=20000,max_optimization_threads=1))
    info=client.get_collection(COLLECTION)
    report=dict(status='ingested_and_verified',collection=COLLECTION,points_count=settings['canonical_papers'],
        run_fingerprint=fingerprint,settings=settings,samples=samples,indexing_status=str(info.status),
        indexed_vectors_count=info.indexed_vectors_count,elapsed_seconds=time.perf_counter()-started)
    json_write(REPORT,report);client.close()
    print(f'Uploaded and verified all {settings["canonical_papers"]:,} points; background HNSW indexing enabled.',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['verify','ingest']);args=parser.parse_args()
    {'verify':verify,'ingest':ingest}[args.action]()
