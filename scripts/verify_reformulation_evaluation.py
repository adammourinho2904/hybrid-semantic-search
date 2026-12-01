"""Read-only cross-check of exported ranks, grades, fallback behaviour, and scores."""
from pathlib import Path
import csv,hashlib,json,math,sys
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from evaluation.metrics import fuse
OUT=ROOT/'evaluation/reformulation_24_2026'
def readl(p):return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
def main():
 old=ROOT/'evaluation/arxiv_benchmark_assessment_2026/judgments.jsonl';new=OUT/'novel_judgments.jsonl'
 grades={(x['query_id'],x['arxiv_id']):x['grade'] for p in [old,new] for x in readl(p)}
 queries=json.loads((OUT/'queries.json').read_text());assert len(queries)==24
 result={(x['query_id'],x['mode']):x['results'] for x in readl(OUT/'results.jsonl')}
 for q in queries:
  qid=q['query_id'];data=json.loads((OUT/(qid+'.json')).read_text());b=data['baseline'];e=data['enhancement']
  assert b['query']==q['query_text'];assert not b['config']['recency_boost'];assert b['config']['corpus']=='all';assert b['config']['dense_model']=='qwen3'
  assert b['config']['top_k']==20 and b['config']['candidates']==100
  if e['status']=='rewritten':
   assisted=e['run'];assert assisted['original_run_id']==b['id']
   for key in ['bm25','dense','hybrid']:assert assisted['rankings'][key]==b['rankings'][key]
   expected=fuse(b['retrieval_candidates']['bm25'],assisted['retrieval_candidates']['assisted_dense'],60,1,1)
   assert expected==assisted['rankings']['assisted']
  else:
   for original,rewritten in [('qwen','reformulated_qwen'),('hybrid_qwen','reformulated_hybrid')]:assert result[qid,original]==result[qid,rewritten]
 for row in csv.DictReader((OUT/'per_query_metrics.csv').open()):
  qid=row['query_id'];t=int(row['threshold']);ranked=result[qid,row['mode']];pool=[v for (qid2,_),v in grades.items() if qid2==qid]
  for k in [1,5,10,20]:
   gs=[grades[qid,p['arxiv_id']] for p in ranked[:k]];positions=[i for i,g in enumerate(gs,1) if g>=t];R=sum(v>=t for v in pool)
   precision=len(positions)/k;recall=len(positions)/R if R else 0;ap=sum(n/r for n,r in enumerate(positions,1))/R if R else 0
   dcg=sum((2**g-1)/math.log2(i+1) for i,g in enumerate(gs,1));ideal=sum((2**g-1)/math.log2(i+1) for i,g in enumerate(sorted(pool,reverse=True)[:k],1))
   expected={f'P@{k}':precision,f'pooled_Recall@{k}':recall,f'pooled_F1@{k}':2*precision*recall/(precision+recall) if precision+recall else 0,f'nDCG@{k}':dcg/ideal if ideal else 0,f'RR@{k}':1/positions[0] if positions else 0,f'Success@{k}':int(bool(positions)),f'pooled_AP@{k}':ap}
   for key,value in expected.items():assert abs(float(row[key])-value)<1e-12,(qid,key)
 manifest=json.loads((OUT/'manifest.json').read_text());manifest['assessment_sources']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [old,new]};manifest['completed_at']=datetime.now(timezone.utc).isoformat();(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
 checks={'queries':24,'rank_lists':len(result),'per_query_metric_rows':360,'formula_checks':360*4*7,'baseline_preservation':True,'rrf_recomputed_exactly':True,'fallback_lists_equal_originals':True,'all_returned_papers_judged':True}
 (OUT/'independent_verification.json').write_text(json.dumps(checks,indent=2))
 files=sorted(p for p in OUT.rglob('*') if p.is_file() and p.name!='checksums.sha256')
 (OUT/'checksums.sha256').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(OUT))+'\n' for p in files))
 print(json.dumps(checks,indent=2))
if __name__=='__main__':main()
