"""Resumable evaluation of the frozen 24-query set through the production API."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,time,urllib.request
ROOT=Path(__file__).resolve().parents[1]
def api(base,path,payload=None):
    request=urllib.request.Request(base+path,data=json.dumps(payload).encode() if payload is not None else None,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(request,timeout=180) as response:return json.load(response)
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--interval',type=float,default=15);parser.add_argument('--base',default='http://127.0.0.1:8000');args=parser.parse_args()
    out=ROOT/'evaluation/reformulation_24_2026';out.mkdir(exist_ok=True)
    src=ROOT/'evaluation/arxiv_benchmark_2026/queries.json';queries=json.loads(src.read_text())
    assert len(queries)==24
    config=dict(dense_model='qwen3',corpus='all',top_k=20,candidates=100,rrf_k=60,bm25_weight=1,dense_weight=1,hnsw_ef=128,exact=False,title_lookup=True,author_lookup=True,recency_boost=False,sort='relevance')
    manifest=out/'manifest.json'
    if not manifest.exists():manifest.write_text(json.dumps({'created_at':datetime.now(timezone.utc).isoformat(),'queries_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'configuration':config,'source_queries':str(src),'provider':api(args.base,'/api/status')['reformulation'],'source_hashes':{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ['evaluation/backend.py','evaluation/query_reformulation.py','evaluation/metrics.py','evaluation/dense_encoders.py']}},indent=2))
    (out/'queries.json').write_text(src.read_text())
    for q in queries:
        qid=q['query_id'];path=out/f'{qid}.json'
        data=json.loads(path.read_text()) if path.exists() else {'query':q}
        if 'enhancement' in data:print(qid,'already completed',flush=True);continue
        if 'baseline' not in data:
            data['baseline']=api(args.base,'/api/search',{'query':q['query_text'],**config});path.write_text(json.dumps(data,indent=2))
        result=api(args.base,'/api/reformulate-search',{'run_id':data['baseline']['id']})
        # Quota failures remain resumable; do not mark them as completed or rotate keys.
        if result.get('reason')=='provider_http_429':
            data.setdefault('attempts',[]).append({'at':datetime.now(timezone.utc).isoformat(),'result':result});path.write_text(json.dumps(data,indent=2))
            print(qid,'QUOTA/RATE LIMIT reached. Progress saved; pause before retry.',flush=True);return
        data['enhancement']=result;data['completed_at']=datetime.now(timezone.utc).isoformat();path.write_text(json.dumps(data,indent=2))
        print(qid,result['status'],result.get('reason',''),result.get('reformulation',result).get('reformulated_query',''),flush=True)
        time.sleep(args.interval)
if __name__=='__main__':main()
