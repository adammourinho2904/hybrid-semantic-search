"""Evaluation-only same-vector ANN check; reuse production QueryEncoder and Qdrant parameters.
Does not change the server or retrieval source. Run after latency sampling.
"""
from pathlib import Path
import sys,json,os,hashlib,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
import numpy as np,torch
from qdrant_client import QdrantClient,models as qm
from evaluation.dense_encoders import QueryEncoder,dense_collection
from scripts.qwen_subset_support import json_write
OUT=ROOT/'reports/full_benchmark_v1'
queries=json.loads((OUT/'queries.frozen.json').read_text())['topics']
client=QdrantClient(url='http://127.0.0.1:6333',timeout=600)
torch.set_num_threads(4)
results=[]
for model in ('qwen3','specter2'):
 encoder=QueryEncoder(model)
 for topic in queries:
  for form in ('natural','technical'):
   query=topic[form+'_query'];vector=encoder.encode(query);repeat=encoder.encode(query)
   assert np.array_equal(vector,repeat),'Repeated CPU encoding changed'
   exact=client.query_points(dense_collection(model),query=vector.tolist(),limit=100,with_payload=['doc_id'],search_params=qm.SearchParams(hnsw_ef=128,exact=True)).points
   ann=client.query_points(dense_collection(model),query=vector.tolist(),limit=100,with_payload=['doc_id'],search_params=qm.SearchParams(hnsw_ef=128,exact=False)).points
   ids=lambda vv:[p.payload['doc_id'] for p in vv]
   e,a=ids(exact),ids(ann)
   old={mode:json.loads((OUT/'runs'/f'{topic["id"]}-{form}-{model}-{mode}.json').read_text()) for mode in ('exact','ann')}
   records={'topic_id':topic['id'],'form':form,'model':model,'vector_sha256':hashlib.sha256(vector.tobytes()).hexdigest(),'vector_norm':float(np.linalg.norm(vector)),'repeat_bitwise_equal':True,
     'exact_ids':e,'ann_ids':a,'overlap_at_10':len(set(e[:10])&set(a[:10]))/10,'overlap_at_100':len(set(e)&set(a))/100,
     'matches_original_exact':e==[p['doc_id'] for p in old['exact']['rankings']['dense']],
     'matches_original_ann':a==[p['doc_id'] for p in old['ann']['rankings']['dense']]}
   results.append(records)
   (OUT/'query_vectors').mkdir(exist_ok=True);np.save(OUT/'query_vectors'/f'{topic["id"]}-{form}-{model}.npy',vector,allow_pickle=False)
   json_write(OUT/'same_vector_audit.json',{'protocol':'Production QueryEncoder; encode twice with exact equality; identical vector passed to both Qdrant search modes with production parameters. This is a separate index diagnostic, not a replacement retrieval ranking.','rows':results})
  print(model,topic['id'],flush=True)
 del encoder
 import gc;gc.collect()
