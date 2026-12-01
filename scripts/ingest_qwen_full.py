"""Verify the complementary Qwen runs and build a separate full-arXiv collection."""
from pathlib import Path
import sys,json,hashlib,sqlite3,time,math,argparse
from datetime import datetime,timezone
from email.utils import parsedate_to_datetime
import numpy as np
from qdrant_client import QdrantClient,models as qm
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.qwen_subset_support import verify_chunk,settings_hash,sha256_file,document_text,json_write
from scripts.ingest_qwen import point_id
from evaluation.corpus import ML_CATEGORIES

COLLECTION='arxiv_qwen3_full'
AUDIT=ROOT/'reports/qwen_full_verification.json'
STATE=ROOT/'reports/qwen_full_ingestion_checkpoint.json'
REPORT=ROOT/'reports/qwen_full_ingestion.json'
SOURCES={'ml_subset':ROOT/'datasets/qwen3_embeddings_ml_2012_plus','remaining':ROOT/'datasets/qwen_full'}
CONTRACT=('model_id','model_revision','embedding_dim','document_format','max_length','pooling','normalization','inference_dtype','save_dtype','attention','query_instruction','query_format','source_sha256')

def inputs():
    runs={name:json.loads((folder/'run_manifest.json').read_text()) for name,folder in SOURCES.items()}
    for run in runs.values():assert run['run_fingerprint']==settings_hash(run['settings'])
    old,new=(runs[k]['settings'] for k in ('ml_subset','remaining'))
    assert all(old[k]==new[k] for k in CONTRACT),'Embedding spaces/source differ'
    assert new['excluded_run_fingerprint']==runs['ml_subset']['run_fingerprint']
    assert new['excluded_papers']==old['canonical_papers']==646042
    assert new['canonical_papers']==2569200
    assert new['excluded_ordered_ids_sha256']==old['ordered_ids_sha256']
    assert new['full_canonical_papers']==3215242
    identity={k:v['run_fingerprint'] for k,v in runs.items()}
    return runs,settings_hash(identity)

def verify():
    started=time.perf_counter();runs,fingerprint=inputs()
    assert sha256_file(ROOT/'datasets/arxiv-metadata-oai-snapshot.json')==runs['remaining']['settings']['source_sha256']
    con=sqlite3.connect(f'file:{ROOT/"datasets/papers.sqlite3"}?mode=ro',uri=True);con.row_factory=sqlite3.Row
    expected_total=con.execute('SELECT COUNT(*) FROM papers').fetchone()[0];assert expected_total==3215242
    def canonical(ml):
        for r in con.execute('SELECT * FROM papers ORDER BY source_position'):
            eligible=bool(set(json.loads(r['categories']))&set(ML_CATEGORIES)) and parsedate_to_datetime(r['submitted_date']).year>=2012
            if eligible==ml:yield r
    seen=set();chunks=[];clean=lambda s:' '.join(str(s or '').split())
    for name,folder in SOURCES.items():
        s=runs[name]['settings'];total=math.ceil(s['canonical_papers']/s['chunk_size'])
        assert {f.name for f in folder.glob('chunk_*.manifest.json')}=={f'chunk_{i:05d}.manifest.json' for i in range(1,total+1)},f'{name}: missing/extra manifests'
        ref=iter(canonical(name=='ml_subset'));digest=hashlib.sha256();count=0
        for index in range(1,total+1):
            record=verify_chunk(folder,index,s);assert record is not None
            metadata=json.loads((folder/f'chunk_{index:05d}.metadata.json').read_text())
            assert len(metadata)==min(s['chunk_size'],s['canonical_papers']-(index-1)*s['chunk_size'])
            for p in metadata:
                r=next(ref);pid=p['doc_id']
                assert pid==r['doc_id'] and p['source_position']==r['source_position'],(name,index,pid,'canonical mismatch')
                assert pid not in seen,(pid,'duplicate or overlapping source runs');seen.add(pid)
                assert p['title']==clean(r['title']) and p['abstract']==clean(r['abstract']),(pid,'text mismatch')
                assert p['authors']==r['authors'] and p['categories']==json.loads(r['categories'])
                assert p['submitted_date']==r['submitted_date'] and p['update_date']==r['update_date']
                assert p['submitted_year']==parsedate_to_datetime(r['submitted_date']).year
                assert p['embedding_text_sha256']==hashlib.sha256(document_text(p).encode()).hexdigest()
                digest.update(f'{r["source_position"]}\t{pid}\n'.encode());count+=1
            chunks.append({'source':name,**record})
            print(f'Verified {name} {index}/{total}: {len(metadata):,}; union {len(seen):,}',flush=True)
        assert next(ref,None) is None and count==s['canonical_papers']
        assert digest.hexdigest()==s['ordered_ids_sha256']
    con.close();assert len(seen)==expected_total
    report={'status':'passed','collection':COLLECTION,'run_fingerprint':fingerprint,'runs':runs,'points_count':len(seen),'chunks':chunks,'source_manifest_hashes':{n:sha256_file(p/'run_manifest.json') for n,p in SOURCES.items()},'metadata_alignment':'every row checked against canonical SQLite; exact disjoint exhaustive coverage','verified_at':datetime.now(timezone.utc).isoformat(),'elapsed_seconds':time.perf_counter()-started}
    json_write(AUDIT,report);print('Audit passed:',len(seen),'unique papers',flush=True)

def chunk_filter(source,index):
    return qm.Filter(must=[qm.FieldCondition(key='source_run',match=qm.MatchValue(value=source)),qm.FieldCondition(key='source_chunk',match=qm.MatchValue(value=index))])

def ingest():
    started=time.perf_counter();runs,fingerprint=inputs();audit=json.loads(AUDIT.read_text())
    assert audit['status']=='passed' and audit['run_fingerprint']==fingerprint and audit['runs']==runs
    alignment=json.loads((ROOT/'reports/qwen_full_encoder_alignment.json').read_text())
    assert alignment['status']=='passed' and alignment['settings']==runs['remaining']['settings'],'Fresh encoder alignment must pass before upload'
    for name,folder in SOURCES.items():assert sha256_file(folder/'run_manifest.json')==audit['source_manifest_hashes'][name]
    client=QdrantClient(host='localhost',port=6333,grpc_port=6334,prefer_grpc=True,timeout=180)
    state=json.loads(STATE.read_text()) if STATE.exists() else {'collection':COLLECTION,'run_fingerprint':fingerprint,'completed_chunks':[],'uploaded_papers':0}
    assert state['collection']==COLLECTION and state['run_fingerprint']==fingerprint
    if not client.collection_exists(COLLECTION):
        assert not state['completed_chunks']
        client.create_collection(COLLECTION,vectors_config=qm.VectorParams(size=1024,distance=qm.Distance.COSINE,on_disk=True,datatype=qm.Datatype.FLOAT16),on_disk_payload=True,
            hnsw_config=qm.HnswConfigDiff(m=16,ef_construct=100,on_disk=True,max_indexing_threads=1),optimizers_config=qm.OptimizersConfigDiff(indexing_threshold=0,max_optimization_threads=1,default_segment_number=4))
        json_write(STATE,state)
        for field,schema in [('doc_id',qm.PayloadSchemaType.KEYWORD),('source_run',qm.PayloadSchemaType.KEYWORD),('source_chunk',qm.PayloadSchemaType.INTEGER),('categories',qm.PayloadSchemaType.KEYWORD),('submitted_year',qm.PayloadSchemaType.INTEGER)]:client.create_payload_index(COLLECTION,field_name=field,field_schema=schema,wait=True)
    else:
        assert STATE.exists(),'Existing target has no ownership checkpoint'
        v=client.get_collection(COLLECTION).config.params.vectors
        assert v.size==1024 and v.distance==qm.Distance.COSINE and v.datatype==qm.Datatype.FLOAT16
    for chunk in audit['chunks']:
        name=chunk['source'];index=chunk['chunk_index'];key=f'{name}:{index}';folder=SOURCES[name]
        if key in state['completed_chunks']:
            assert client.count(COLLECTION,count_filter=chunk_filter(name,index),exact=True).count==chunk['rows'];continue
        for info in chunk['files'].values():assert sha256_file(folder/info['name'])==info['sha256'],'Artifact changed after verification'
        metadata=json.loads((folder/f'chunk_{index:05d}.metadata.json').read_text());vectors=np.load(folder/f'chunk_{index:05d}.embeddings.npy',mmap_mode='r',allow_pickle=False)
        tick=time.perf_counter()
        for start in range(0,len(metadata),256):
            rows=metadata[start:start+256]
            payload=[{k:p[k] for k in ('doc_id','categories','submitted_year','source_position')}|{'source_run':name,'source_chunk':index,'run_fingerprint':fingerprint} for p in rows]
            client.upload_collection(COLLECTION,vectors=np.asarray(vectors[start:start+len(rows)],dtype=np.float32),ids=[point_id(p['doc_id']) for p in rows],payload=payload,batch_size=256,parallel=1,wait=True,max_retries=5)
        assert client.count(COLLECTION,count_filter=chunk_filter(name,index),exact=True).count==len(metadata)
        state['completed_chunks'].append(key);state['uploaded_papers']+=len(metadata);json_write(STATE,state)
        print(f'Uploaded {key}: {len(metadata):,} in {time.perf_counter()-tick:.1f}s; total {state["uploaded_papers"]:,}',flush=True)
    assert client.count(COLLECTION,exact=True).count==audit['points_count']
    samples=[]
    for chunk in audit['chunks']:
        name=chunk['source'];index=chunk['chunk_index'];folder=SOURCES[name]
        pid=json.loads((folder/f'chunk_{index:05d}.ids.json').read_text())[0]
        original=np.load(folder/f'chunk_{index:05d}.embeddings.npy',mmap_mode='r',allow_pickle=False)[0].astype(np.float32)
        stored=client.retrieve(COLLECTION,[point_id(pid)],with_vectors=True)[0]
        cosine=float(np.dot(original,stored.vector)/(np.linalg.norm(original)*np.linalg.norm(stored.vector)))
        assert stored.payload['doc_id']==pid and stored.payload['source_run']==name and cosine>.9999
        samples.append({'source':name,'chunk':index,'doc_id':pid,'stored_vector_cosine':cosine})
    client.update_collection(COLLECTION,optimizers_config=qm.OptimizersConfigDiff(indexing_threshold=20000,max_optimization_threads=1))
    info=client.get_collection(COLLECTION)
    json_write(REPORT,{'status':'ingested_and_verified','collection':COLLECTION,'run_fingerprint':fingerprint,'points_count':audit['points_count'],'runs':runs,'samples':samples,'source_manifest_hashes':audit['source_manifest_hashes'],'indexing_status':str(info.status),'indexed_vectors_count':info.indexed_vectors_count,'elapsed_seconds':time.perf_counter()-started,'completed_at':datetime.now(timezone.utc).isoformat()})
    client.close();print('Full Qwen ingestion verified; HNSW indexing enabled.',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['verify','ingest']);args=p.parse_args();{'verify':verify,'ingest':ingest}[args.action]()
