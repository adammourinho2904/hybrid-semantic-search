"""Checkpointed, unchanged-API evaluation. Relevance labels are assessor-authored data."""
from pathlib import Path
import sys,json,hashlib,random,statistics,sqlite3,csv,math,time,datetime,argparse
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.export_evaluation_pool import request_json
from scripts.qwen_subset_support import json_write
from evaluation.metrics import evaluate
OUT=ROOT/'reports/full_benchmark_v1'
RUNS=OUT/'runs'
BASE='http://127.0.0.1:8000'
FILES=['evaluation/backend.py','evaluation/dense_encoders.py','evaluation/corpus.py','evaluation/metrics.py','evaluation/static/app.js']
MODELS=('qwen3','specter2');METHODS=('bm25','dense','hybrid');FORMS=('natural','technical')
def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def hashes():return {f:sha(ROOT/f) for f in FILES}
def runpath(qid,model,mode):return RUNS/f'{qid}-{model}-{mode}.json'
def topic_queries(topic):
    return [(topic['id']+'-'+form,topic[form+'_query'],form) for form in FORMS]

def freeze():
    OUT.mkdir(parents=True,exist_ok=True);RUNS.mkdir(exist_ok=True)
    draft=load(ROOT/'evaluation/proposed_benchmark_v1/queries.draft.json')
    frozen={'topics':draft['topics'],'diagnostics':draft['diagnostics'],'known_item_controls':[],
            'scope':'24 research needs x natural/technical; no title lookup; BM25/dense/RRF for Qwen and SPECTER; exact and ANN; diagnostics separate',
            'seed':20261025,'corpus':'all','canonical_papers':3215242,
            'preflight':'First existence-example full abstracts inspected before collection; not automatic gold labels.'}
    path=OUT/'queries.frozen.json'
    if path.exists():assert load(path)==frozen,'Frozen queries changed'
    else:json_write(path,frozen)
    status={m:request_json(BASE,'/api/status?dense_model='+m) for m in MODELS}
    assert all(s['ready'] and s['points_count']==3215242 and s['qdrant_status']=='green' and s['optimizer_status']=='ok' for s in status.values()),status
    path=OUT/'manifest.json'
    if path.exists():
        manifest=load(path);assert manifest['source_hashes']==hashes() and manifest['query_sha256']==sha(OUT/'queries.frozen.json')
    else:
        manifest={'started_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'source_hashes':hashes(),'query_sha256':sha(OUT/'queries.frozen.json'),'status_before':status,
                  'config':{'corpus':'all','top_k':20,'candidates':100,'rrf_k':60,'bm25_weight':1,'dense_weight':1,'hnsw_ef':128},
                  'assessment':'provisional assistant labels; no independent human assessor; source/paper evidence retained',
                  'independent_discovery_topics':24,'text_queries':48,'title_queries_excluded':True}
        json_write(path,manifest)
    return frozen,manifest

def collect():
    frozen,manifest=freeze()
    for model in MODELS:
        for ti,topic in enumerate(frozen['topics']):
            criterion='; '.join(topic['required_facets'])
            for qid,text,form in topic_queries(topic):
                for mode in (('exact','ann') if ti%2==0 else ('ann','exact')):
                    path=runpath(qid,model,mode)
                    if path.exists():
                        r=load(path);assert r['query']==text and r['config']['exact']==(mode=='exact');continue
                    config={**manifest['config'],'query':text,'intent':criterion,'dense_model':model,'exact':mode=='exact'}
                    r=request_json(BASE,'/api/search',config,timeout=600)
                    assert r['retrieval_corpus']['documents']==3215242
                    assert r['provenance']['collection']==('arxiv_qwen3_full' if model=='qwen3' else 'arxiv_specter2_full')
                    assert all(len(v)>=20 and len({x['doc_id'] for x in v})==len(v) for v in r['rankings'].values())
                    assert all(x['doc_id'] in r['papers'] for v in r['rankings'].values() for x in v[:20])
                    json_write(path,r)
                    print(model,qid,mode,round(r['timings']['dense_total_ms']),'ms',flush=True)
    assert hashes()==manifest['source_hashes']
    pools()

def pools():
    frozen=load(OUT/'queries.frozen.json');db=sqlite3.connect(f'file:{ROOT/"datasets/papers.sqlite3"}?mode=ro',uri=True);db.row_factory=sqlite3.Row
    (OUT/'pools').mkdir(exist_ok=True);(OUT/'judgments').mkdir(exist_ok=True)
    for t in frozen['topics']:
        papers={};top10=set();origins={};bm_reference={}
        for qid,text,form in topic_queries(t):
            for m in MODELS:
                for mode in ('exact','ann'):
                    r=load(runpath(qid,m,mode));bm=r['rankings']['bm25']
                    if form in bm_reference:assert bm_reference[form]==bm,'BM25 changed across models/exactness'
                    else:bm_reference[form]=bm
                    for meth,values in r['rankings'].items():
                        for rank,x in enumerate(values[:20],1):
                            pid=x['doc_id'];papers[pid]=r['papers'][pid]
                            origins.setdefault(pid,[]).append([form,m,mode,meth,rank])
                            if rank<=10:top10.add(pid)
        for ex in t['example_papers']:
            pid=ex['arxiv_id'];r=db.execute('SELECT doc_id,title,abstract,authors,categories,submitted_date,update_date FROM papers WHERE doc_id=?',(pid,)).fetchone()
            assert r is not None;p=dict(r);p['categories']=json.loads(p['categories']);papers[pid]=p
        ids=sorted(papers);random.Random(f'20261025:{t["id"]}').shuffle(ids)
        json_write(OUT/'pools'/f'{t["id"]}.json',{'topic':t,'papers':[papers[p] for p in ids]})
        json_write(OUT/'pools'/f'{t["id"]}.rank_map.json',{'origins':origins,'top10_ids':sorted(top10)})
        print('POOL',t['id'],len(papers),'top10',len(top10),flush=True)
    db.close()

def diagnostics():
    frozen=load(OUT/'queries.frozen.json');manifest=load(OUT/'manifest.json')
    for model in MODELS:
        for d in frozen['diagnostics']:
            path=runpath(d['id'],model,'ann')
            if path.exists():continue
            r=request_json(BASE,'/api/search',{**manifest['config'],'query':d['query'],'dense_model':model},timeout=600)
            json_write(path,r);print('DIAGNOSTIC',model,d['id'],flush=True)

def latency():
    frozen=load(OUT/'queries.frozen.json');manifest=load(OUT/'manifest.json');path=OUT/'latency_samples.json'
    samples=load(path) if path.exists() else []
    done={(r['model'],r['topic_id'],r['repeat']) for r in samples}
    # Balanced alternating blocks keep only one large encoder resident at a time.
    for repeat in range(6):
        order=MODELS if repeat%2==0 else tuple(reversed(MODELS))
        for model in order:
            topics=frozen['topics'].copy();random.Random(20261025+repeat).shuffle(topics)
            for t in topics:
                if (model,t['id'],repeat) in done:continue
                r=request_json(BASE,'/api/search',{**manifest['config'],'query':t['natural_query'],'dense_model':model,'intent':'; '.join(t['required_facets'])},timeout=600)
                reference=load(runpath(t['id']+'-natural',model,'ann'))
                stable={method:[x['doc_id'] for x in r['rankings'][method][:10]]==[x['doc_id'] for x in reference['rankings'][method][:10]] for method in METHODS}
                samples.append({'model':model,'topic_id':t['id'],'repeat':repeat,'warmup':repeat==0,'timings':r['timings'],'top10_stable':stable})
                json_write(path,samples)
            print('LATENCY',model,'repeat',repeat,'finished',flush=True)

def score():
    frozen=load(OUT/'queries.frozen.json');manifest=load(OUT/'manifest.json');assert hashes()==manifest['source_hashes']
    assert sha(OUT/'queries.frozen.json')==manifest['query_sha256']
    from scripts.benchmark_assessment import assessment
    rows=[];agreement=[];all_judgments={};total=0
    for t in frozen['topics']:
        tid=t['id'];_,paper_map,j=assessment(tid)
        assert set(j)==set(paper_map),(tid,'incomplete final pool judgments')
        assert all(type(v['grade'])==int and 0<=v['grade']<=3 and v['reason'].strip() for v in j.values())
        grades={pid:v['grade'] for pid,v in j.items()};all_judgments[tid]=j;total+=len(j)
        for qid,text,form in topic_queries(t):
            for model in MODELS:
                exact=load(runpath(qid,model,'exact'));ann=load(runpath(qid,model,'ann'))
                for k in (10,100):
                    a={x['doc_id'] for x in ann['rankings']['dense'][:k]};e={x['doc_id'] for x in exact['rankings']['dense'][:k]}
                    agreement.append({'topic_id':tid,'form':form,'model':model,'k':k,'ann_exact_overlap':len(a&e)/k})
                for mode,r in [('exact',exact),('ann',ann)]:
                    for method,items in r['rankings'].items():
                        ranking=[x['doc_id'] for x in items];met=evaluate(ranking,ranking,grades,10);met.pop('candidate_pooled_recall')
                        met['precision_at_5']=evaluate(ranking,ranking,grades,5)['precision_at_k']
                        met['mrr_at_k']=next((1/(i+1) for i,pid in enumerate(ranking[:10]) if grades[pid]>=2),0)
                        met['success_at_10']=int(any(grades[pid]>=2 for pid in ranking[:10]));assert met['judged_at_k']==10
                        rows.append({'topic_id':tid,'domain':t['domain'],'form':form,'model':model,'mode':mode,'method':method,**met})
    aggregate=[]
    for form in FORMS:
        for mode in ('exact','ann'):
            for model in MODELS:
                for method in METHODS:
                    rr=[r for r in rows if (r['form'],r['mode'],r['model'],r['method'])==(form,mode,model,method)]
                    values={key:statistics.mean(r[key] for r in rr if r[key] is not None) if any(r[key] is not None for r in rr) else None for key in ['precision_at_5','precision_at_k','ndcg_at_k','mrr_at_k','success_at_10','pooled_recall_at_k']}
                    aggregate.append({'form':form,'mode':mode,'model':model,'method':method,**values})
    json_write(OUT/'metrics.json',{'status':'provisional_assistant_assessment','assessed_topic_paper_pairs':total,'per_query':rows,'aggregate':aggregate,'ann_agreement':agreement})
    for name,values in [('metrics',rows),('ann_agreement',agreement)]:
        with (OUT/(name+'.csv')).open('w') as f:w=csv.DictWriter(f,fieldnames=list(values[0]));w.writeheader();w.writerows(values)
    json_write(OUT/'judgments.json',all_judgments)
    print(json.dumps(aggregate,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['collect','pools','diagnostics','latency','score']);a=p.parse_args();globals()[a.action]()
