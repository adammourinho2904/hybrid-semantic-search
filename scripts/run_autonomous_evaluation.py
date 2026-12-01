"""Isolated diagnostic benchmark: never writes interface runs or human judgments."""
import json,time,random,sys,threading,subprocess,os,platform
from pathlib import Path
import numpy as np,psutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from evaluation.backend import Engine,SearchInput
from qdrant_client import models as qm
OUT=ROOT/'reports/autonomous_evaluation';OUT.mkdir(exist_ok=True)
def save(name,value):(OUT/name).write_text(json.dumps(value,indent=2)+'\n')

def main():
 queries=json.loads((ROOT/'evaluation/benchmark_queries.json').read_text())
 engine=Engine();process=psutil.Process();stop=threading.Event();resources=[]
 try:qpid=int(subprocess.check_output(['docker','inspect','-f','{{.State.Pid}}','qdrant'],text=True));qprocess=psutil.Process(qpid)
 except Exception:qprocess=None
 def monitor():
  while not stop.is_set():
   resources.append({'time':time.time(),'benchmark_rss':process.memory_info().rss,'qdrant_rss':sum(x.memory_info().rss for x in [qprocess,*qprocess.children(recursive=True)]) if qprocess else None,'system_available':psutil.virtual_memory().available})
   stop.wait(1)
 thread=threading.Thread(target=monitor,daemon=True);thread.start()
 started=time.time();engine.initialize();assert engine.ready,engine.error
 status=engine.status();assert status['qdrant_status']=='green' and status['optimizer_status']=='ok'
 print('Engine ready; index green. Beginning baseline retrieval.',flush=True)
 runs={};latency=[]
 for i,q in enumerate(queries):
  run=engine.search(SearchInput(query=q['query'],intent=q['intent'],top_k=10,candidates=100,hnsw_ef=128))
  runs[q['id']]=run
  latency.append({'query_id':q['id'],'repeat':0,'query_type':q['type'],**run['timings']})
  save('baseline_runs.json',runs)
  print(f'Baseline {q["id"]}: {run["timings"]["comparison_total_ms"]:.0f}ms',flush=True)
 # Blinded top-five union, independent deterministic shuffled ordering.
 pool={}
 for q in queries:
  if q['type']=='known_paper':continue
  run=runs[q['id']];ids=list({x['doc_id'] for items in run['rankings'].values() for x in items[:5]})
  random.Random(q['id']+'blind-v1').shuffle(ids)
  pool[q['id']]={'query':q['query'],'intent':q['intent'],'papers':[{'doc_id':pid,**run['papers'][pid]} for pid in ids]}
 save('blind_pool.json',pool)
 for repeat in [1,2]:
  order=list(queries);random.Random(101+repeat).shuffle(order)
  for q in order:
   r=engine.search(SearchInput(query=q['query'],intent=q['intent'],top_k=5,candidates=100,hnsw_ef=128))
   latency.append({'query_id':q['id'],'repeat':repeat,'query_type':q['type'],**r['timings']})
  print(f'Latency repeat {repeat} complete',flush=True)
 save('latency_samples.json',latency)
 ann=[]
 for q in queries:
  vector=engine.encode(q['query']).tolist();t=time.perf_counter()
  exact=engine.client.query_points('arxiv_specter2_full',query=vector,limit=100,with_payload=False,search_params=qm.SearchParams(exact=True)).points
  exact_ms=(time.perf_counter()-t)*1000;truth=[str(p.id) for p in exact]
  for ef in [128,256,512]:
   t=time.perf_counter();hits=engine.client.query_points('arxiv_specter2_full',query=vector,limit=100,with_payload=False,search_params=qm.SearchParams(hnsw_ef=ef)).points
   ms=(time.perf_counter()-t)*1000;ids=[str(p.id) for p in hits]
   ann.append({'query_id':q['id'],'query_type':q['type'],'ef':ef,'recall_at_10':len(set(ids[:10])&set(truth[:10]))/10,'recall_at_100':len(set(ids)&set(truth))/100,'search_ms':ms,'exact_search_ms':exact_ms})
  print(f'Exact/ANN reference {q["id"]} complete',flush=True)
 save('ann_samples.json',ann)
 stop.set();thread.join(timeout=3)
 save('resources.json',{'samples':resources,'benchmark_peak_rss':max(r['benchmark_rss'] for r in resources),'qdrant_peak_rss':max((r['qdrant_rss'] or 0) for r in resources),'minimum_system_available':min(r['system_available'] for r in resources)})
 save('environment.json',{'started_unix':started,'elapsed_seconds':time.time()-started,'platform':platform.platform(),'python':sys.version,'cpu':platform.processor(),'logical_cpus':psutil.cpu_count(),'ram_bytes':psutil.virtual_memory().total,'initial_status':status,'final_status':engine.status(),'quality_cutoff':5,'candidate_depth':100,'rrf_constant':60,'weights':[1,1],'latency_passes':3,'quality_assessor':'Assistant automated assessment of blinded paper titles and abstracts; no human gold labels.','query_set':'evaluation/benchmark_queries.json','tuning_performed':False})
 print('Benchmark execution complete.',flush=True)
if __name__=='__main__':main()
