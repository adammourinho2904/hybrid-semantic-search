import json,csv,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from evaluation.metrics import evaluate
OUT=ROOT/'reports/autonomous_evaluation'
def load(name):return json.loads((OUT/name).read_text())
def save(name,x):(OUT/name).write_text(json.dumps(x,indent=2)+'\n')
def csvfile(name,rows):
 with (OUT/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 queries=json.loads((ROOT/'evaluation/benchmark_queries.json').read_text());runs=load('baseline_runs.json');judged=load('automated_judgments.json');pool=load('blind_pool.json')
 metrics=[];known=[]
 for q in queries:
  run=runs[q['id']]
  if q['type']=='known_paper':
   for method,items in run['rankings'].items():
    rank=next((i+1 for i,x in enumerate(items) if x['doc_id']==q['target_id']),None)
    known.append({'query_id':q['id'],'query':q['query'],'target_id':q['target_id'],'method':method,'rank':rank,'success_at_1':int(rank==1),'success_at_5':int(rank is not None and rank<=5),'success_at_10':int(rank is not None and rank<=10),'success_at_100':int(rank is not None and rank<=100),'rr_at_10':1/rank if rank is not None and rank<=10 else 0,'rr_at_100':1/rank if rank is not None and rank<=100 else 0})
  else:
   ids={p['doc_id'] for p in pool[q['id']]['papers']};assert set(judged[q['id']])==ids
   grades={pid:x['grade'] for pid,x in judged[q['id']].items()}
   for method,items in run['rankings'].items():
    for threshold in [1,2,3]:
     m=evaluate([x['doc_id'] for x in items],[x['doc_id'] for x in items],grades,k=5,relevant_threshold=threshold)
     assert not m['provisional']
     metrics.append({'query_id':q['id'],'query_type':q['type'],'query':q['query'],'method':method,'relevance_threshold':threshold,**m})
 primary=[m for m in metrics if m['relevance_threshold']==2]
 quality={}
 for group in ['all_topics','vague','technical']:
  quality[group]={}
  for method in ['bm25','dense','hybrid']:
   rows=[x for x in primary if x['method']==method and (group=='all_topics' or x['query_type']==group)]
   keys=['precision_at_k','ndcg_at_k','mrr_at_k','pooled_recall_at_k','candidate_pooled_recall']
   means={key:float(np.mean([x[key] for x in rows if x[key] is not None])) if any(x[key] is not None for x in rows) else None for key in keys}
   quality[group][method]={'queries':len(rows),**means,'queries_with_no_relevant_top5':sum(x['precision_at_k']==0 for x in rows)}
 knownsummary={method:{key:float(np.mean([x[key] for x in known if x['method']==method])) for key in ['success_at_1','success_at_5','success_at_10','success_at_100','rr_at_10','rr_at_100']} for method in ['bm25','dense','hybrid']}
 lat=load('latency_samples.json');latency={}
 for method,key in [('bm25','bm25_ms'),('dense','dense_total_ms'),('hybrid','hybrid_pipeline_ms'),('query_encoding','query_encoding_ms'),('metadata','metadata_ms'),('comparison_total','comparison_total_ms')]:
  values=np.array([x[key] for x in lat]);latency[method]={'samples':len(values),'median_ms':float(np.median(values)),'p95_ms':float(np.percentile(values,95)),'min_ms':float(values.min()),'max_ms':float(values.max())}
 ann=load('ann_samples.json');annsummary={}
 for ef in [128,256,512]:
  rows=[x for x in ann if x['ef']==ef]
  annsummary[ef]={key:float(np.mean([r[key] for r in rows])) for key in ['recall_at_10','recall_at_100']}
  annsummary[ef].update(median_search_ms=float(np.median([r['search_ms'] for r in rows])),min_recall_at_100=min(r['recall_at_100'] for r in rows),perfect_at_100=sum(r['recall_at_100']==1 for r in rows))
 annsummary['exact']={'median_search_ms':float(np.median([r['exact_search_ms'] for r in ann if r['ef']==128]))}
 paired={};rng=np.random.default_rng(20261022)
 for group in ['all_topics','vague']:
  ids=[q['id'] for q in queries if q['type']!='known_paper' and (group=='all_topics' or q['type']=='vague')]
  values={(x['query_id'],x['method']):x['ndcg_at_k'] for x in primary}
  paired[group]={}
  for a,b in [('hybrid','bm25'),('hybrid','dense'),('dense','bm25')]:
   differences=np.array([values[(qid,a)]-values[(qid,b)] for qid in ids])
   means=rng.choice(differences,size=(10000,len(differences)),replace=True).mean(axis=1)
   paired[group][f'{a}_minus_{b}']={'mean_ndcg_difference':float(differences.mean()),'bootstrap_95_percent_interval':np.percentile(means,[2.5,97.5]).tolist(),'wins':int((differences>1e-9).sum()),'ties':int((abs(differences)<=1e-9).sum()),'losses':int((differences< -1e-9).sum())}
 sensitivity={threshold:{method:float(np.mean([x['precision_at_k'] for x in metrics if x['method']==method and x['relevance_threshold']==threshold])) for method in ['bm25','dense','hybrid']} for threshold in [1,2,3]}
 summary={'quality':quality,'known_paper':knownsummary,'latency':latency,'ann':annsummary,'paired_ndcg':paired,'precision_grade_threshold_sensitivity':sensitivity,'graded_queries':len(judged),'query_paper_judgments':sum(map(len,judged.values()))}
 save('summary.json',summary);csvfile('topic_metrics.csv',metrics);csvfile('known_paper_metrics.csv',known);csvfile('latency_samples.csv',lat);csvfile('ann_samples.csv',ann)
 print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
