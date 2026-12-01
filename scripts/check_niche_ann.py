"""Compare saved approximate top tens with exact Qdrant results via the existing API.
This diagnoses approximation only; new exact results are not assigned relevance grades.
"""
import argparse
import json
import random
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.export_evaluation_pool import request_json,source_hashes
from scripts.evaluate_niche import write_json

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--output',type=Path,default=ROOT/'reports/niche_v2')
 p.add_argument('--api-url',default='http://127.0.0.1:8000')
 args=p.parse_args();base=args.output;dest=base/'ann_diagnostic';dest.mkdir(exist_ok=True)
 data=json.loads((base/'topics.frozen.json').read_text());pool=json.loads((base/'pool.json').read_text());before=source_hashes()
 order=list(data['topics']);random.Random(data['seed']).shuffle(order);rows=[]
 for topic in order:
  q=next(q for q in topic['queries'] if q['variant']==data['reference_variant'])
  saved=json.loads((base/'runs'/(q['id']+'.json')).read_text());path=dest/(q['id']+'.exact.json')
  if path.exists():exact=json.loads(path.read_text())
  else:
   exact=request_json(args.api_url,'/api/search',dict(saved['config'],query=q['text'],intent=topic['intent'],exact=True))
   write_json(path,exact)
  a=[x['doc_id'] for x in saved['rankings']['dense'][:10]];b=[x['doc_id'] for x in exact['rankings']['dense'][:10]]
  row=dict(query_id=q['id'],ann_exact_top10_overlap=len(set(a)&set(b))/len(b) if b else None,
           ann_ids=a,exact_ids=b,new_unjudged_exact_ids=[pid for pid in b if pid not in pool[topic['id']]])
  rows.append(row);print(q['id'],row['ann_exact_top10_overlap'],flush=True)
  write_json(dest/'summary.json',dict(status='in_progress',queries=rows))
 assert source_hashes()==before,'Retrieval source changed during diagnostic.'
 write_json(dest/'summary.json',dict(status='complete',queries=rows,mean_overlap=sum(r['ann_exact_top10_overlap'] for r in rows)/len(rows),
    retrieval_sources_unchanged=True,notes=['Exact results only diagnose approximation, not relevance.','New exact papers are unjudged; no exact-search quality metrics calculated.','Saved ANN and new exact calls are separated in time; timings are not compared.','Only the twelve brief variants were tested.']))
if __name__=='__main__':main()
