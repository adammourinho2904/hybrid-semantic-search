"""Balanced ANN timing follow-up with fixed query vectors and corrected resource sampling."""
import json,time,random,threading,subprocess,sys,uuid
from pathlib import Path
import numpy as np,psutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from evaluation.backend import Engine
from qdrant_client import models as qm
OUT=ROOT/'reports/autonomous_evaluation'
def save(n,x):(OUT/n).write_text(json.dumps(x,indent=2)+'\n')
def main():
 queries=json.loads((ROOT/'evaluation/benchmark_queries.json').read_text());engine=Engine();process=psutil.Process();qprocess=psutil.Process(int(subprocess.check_output(['docker','inspect','-f','{{.State.Pid}}','qdrant'],text=True)))
 resources=[];stop=threading.Event()
 def monitor():
  while not stop.is_set():
   tree=[qprocess,*qprocess.children(recursive=True)]
   resources.append({'time':time.time(),'engine_rss':process.memory_info().rss,'qdrant_tree_rss':sum(p.memory_info().rss for p in tree),'system_available':psutil.virtual_memory().available})
   stop.wait(1)
 thread=threading.Thread(target=monitor,daemon=True);thread.start();engine.initialize();assert engine.ready,engine.error
 vectors={q['id']:engine.encode(q['query']).tolist() for q in queries};save('query_vectors.json',vectors)
 references={};namespace=uuid.uuid5(uuid.NAMESPACE_URL,'https://arxiv.org/abs/')
 for q in queries:
  t=time.perf_counter();points=engine.client.query_points('arxiv_specter2_full',query=vectors[q['id']],limit=100,with_payload=False,search_params=qm.SearchParams(exact=True)).points
  ids=[str(p.id) for p in points];reference={'point_ids':ids,'scores':[p.score for p in points],'exact_ms':(time.perf_counter()-t)*1000}
  if 'target_id' in q:
   target=str(uuid.uuid5(namespace,q['target_id']));reference['known_target_rank']=ids.index(target)+1 if target in ids else None
  references[q['id']]=reference
 save('exact_references.json',references)
 records=[]
 for repeat in range(3):
  tasks=[(q,ef) for q in queries for ef in [128,256,512]];random.Random(20261022+repeat).shuffle(tasks)
  for q,ef in tasks:
   t=time.perf_counter();hits=engine.client.query_points('arxiv_specter2_full',query=vectors[q['id']],limit=100,with_payload=False,search_params=qm.SearchParams(hnsw_ef=ef)).points
   ms=(time.perf_counter()-t)*1000;ids=[str(p.id) for p in hits];truth=references[q['id']]['point_ids']
   records.append({'repeat':repeat,'query_id':q['id'],'ef':ef,'search_ms':ms,**{f'recall_at_{k}':len(set(ids[:k])&set(truth[:k]))/k for k in [5,10,100]}})
  save('ann_balanced_samples.json',records);print(f'Balanced ANN repeat {repeat+1}/3 complete',flush=True)
 stop.set();thread.join(timeout=3)
 save('ann_balanced_resources.json',{'samples':resources,'engine_peak_rss':max(x['engine_rss'] for x in resources),'qdrant_tree_peak_rss':max(x['qdrant_tree_rss'] for x in resources),'minimum_system_available':min(x['system_available'] for x in resources),'scope':'sampled RSS during corrected balanced ANN follow-up; process-tree Qdrant measurement includes memory-mapped resident pages'})
 summary={}
 for ef in [128,256,512]:
  rows=[r for r in records if r['ef']==ef]
  summary[ef]={'samples':len(rows),'mean_recall_at_5':float(np.mean([x['recall_at_5'] for x in rows])),'mean_recall_at_10':float(np.mean([x['recall_at_10'] for x in rows])),'mean_recall_at_100':float(np.mean([x['recall_at_100'] for x in rows])),'minimum_recall_at_100':min(x['recall_at_100'] for x in rows),'median_ms':float(np.median([x['search_ms'] for x in rows])),'p95_ms':float(np.percentile([x['search_ms'] for x in rows],95))}
 save('ann_balanced_summary.json',summary);print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
