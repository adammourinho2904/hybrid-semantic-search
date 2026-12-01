"""Export shuffled novel evidence without retrieval ranks or mode labels."""
from pathlib import Path
import json,random,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from evaluation.backend import paper_metadata
OUT=ROOT/'evaluation/reformulation_24_2026'
def readl(p):return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def methods(data):
 b=data['baseline'];e=data.get('enhancement',{});enhanced=e.get('run',b)
 dense=enhanced.get('retrieval_candidates',{}).get('assisted_dense',b['rankings']['dense'])
 result={'bm25':b['rankings']['bm25'][:20],'qwen':b['rankings']['dense'][:20],'hybrid_qwen':b['rankings']['hybrid'][:20], 'reformulated_qwen':dense[:20], 'reformulated_hybrid':enhanced['rankings'].get('assisted',b['rankings']['hybrid'])[:20]}
 if data.get('control'):result['reformulated_bm25']=data['control']['rankings']['bm25'][:20]
 elif e.get('status')!='rewritten':result['reformulated_bm25']=result['bm25']
 return result
if __name__=='__main__':
 existing={(j['query_id'],j['arxiv_id']) for j in readl(ROOT/'evaluation/arxiv_benchmark_assessment_2026/judgments.jsonl')}
 folder=OUT/'blind_novel';folder.mkdir(exist_ok=True);counts={}
 for path in sorted(OUT.glob('G*.json')):
  data=json.loads(path.read_text());qid=path.stem
  if 'enhancement' not in data:continue
  ids=sorted({x['doc_id'] for items in methods(data).values() for x in items if (qid,x['doc_id']) not in existing})
  md=paper_metadata(ids);random.Random(42+int(qid[1:3])*2+int(qid.endswith('N'))).shuffle(ids)
  records=[{'paper_label':f'P{i}','arxiv_id':pid,'title':md[pid]['title'],'abstract':md[pid]['abstract']} for i,pid in enumerate(ids,1)]
  target=folder/f'{qid}.json';content={'query_id':qid,'query':data['query']['query_text'],'papers':records}
  # Label identity is verified when loading judgments, so updates cannot silently misalign labels.
  target.write_text(json.dumps(content,ensure_ascii=False,indent=2));counts[qid]=len(records)
 print(json.dumps(counts))
