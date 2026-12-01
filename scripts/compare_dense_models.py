"""Dense-only assessment using unchanged API dense rankings and component timings.

The API also executes its other branches; these are discarded, never evaluated.
Usage: .venv/bin/python scripts/compare_dense_models.py collect|report
"""
from pathlib import Path
import sys,json,hashlib,random,statistics,datetime,csv

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.export_evaluation_pool import request_json
from evaluation.metrics import evaluate

OUT=ROOT/'reports/dense_comparison_v1'
MODELS=('qwen3','specter2')
FILES=['evaluation/backend.py','evaluation/dense_encoders.py','evaluation/corpus.py','evaluation/metrics.py']
def dump(path,value):path.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')
def hashes():return {f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in FILES}
def load(name):return json.loads((OUT/name).read_text())

def collect():
    OUT.mkdir(exist_ok=True,parents=True)
    queries=json.loads((ROOT/'evaluation/natural_queries_v1/queries.json').read_text())
    dump(OUT/'queries.json',queries)
    manifest={'created_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'source_before':hashes(),
              'protocol':'Unchanged queries; identical ML 2012+ corpus; dense only; existing API dense branch; no rewrites/reranker/fusion in assessment. Other API branches discarded.',
              'top_k':10,'candidates':100,'hnsw_ef':128,'exact':False,'seed':20261023,'models':{}}
    old=json.loads((ROOT/'reports/natural_queries_v1/judgments.json').read_text())
    for model in MODELS:
        for q in queries:
            target=OUT/f'{q["id"]}_{model}.json'
            if target.exists():continue
            payload={'query':q['query'],'intent':q['criterion'],'dense_model':model,'corpus':'ml_2012_plus','top_k':10,'candidates':100,'hnsw_ef':128,'exact':False}
            r=request_json('http://127.0.0.1:8000','/api/search',payload)
            top=r['rankings']['dense'][:10]
            assert len(top)==10 and len({p['doc_id'] for p in top})==10
            assert r['retrieval_corpus']['documents']==646042
            timings=[r['timings']]
            for repeat in range(2):
                again=request_json('http://127.0.0.1:8000','/api/search',payload)
                assert [p['doc_id'] for p in again['rankings']['dense'][:10]]==[p['doc_id'] for p in top]
                timings.append(again['timings'])
            dump(target,{'query':q,'model':model,'ranking':r['rankings']['dense'],
                         'papers':{p['doc_id']:r['papers'][p['doc_id']] for p in top},
                         'timings':timings,'provenance':r['provenance'],'index_status':r['index_status'],'config':r['config']})
            manifest['models'][model]=r['provenance']
            print(model,q['id'],'10 results; median dense ms',round(statistics.median(t['dense_total_ms'] for t in timings)),flush=True)
    inherited={}
    for q in queries:
        papers={}
        for model in MODELS:papers.update(load(f'{q["id"]}_{model}.json')['papers'])
        ids=sorted(papers);random.Random('20261023:'+q['id']).shuffle(ids)
        dump(OUT/f'{q["id"]}_pool.json',[papers[pid] for pid in ids])
        inherited[q['id']]={pid:{**old[q['id']][pid],'origin':'previous same-query assistant assessment'} for pid in ids if pid in old[q['id']]}
        missing=[papers[pid] for pid in ids if pid not in inherited[q['id']]]
        dump(OUT/f'{q["id"]}_unjudged.json',{'query':q,'papers':missing})
        print(q['id'],'pool',len(ids),'previously judged',len(inherited[q['id']]),'new',len(missing),flush=True)
    if not (OUT/'judgments.json').exists():dump(OUT/'judgments.json',inherited)
    manifest['source_after']=hashes();assert manifest['source_before']==manifest['source_after']
    # Provenance is also recovered when resuming a completed collection.
    manifest['models']={m:load(f'S01_{m}.json')['provenance'] for m in MODELS}
    dump(OUT/'manifest.json',manifest)

def report():
    queries=load('queries.json');judgments=load('judgments.json');manifest=load('manifest.json')
    assert manifest['source_before']==manifest['source_after']==hashes()
    rows=[];details={}
    for q in queries:
        qid=q['id'];pool=load(qid+'_pool.json');grades={pid:v['grade'] for pid,v in judgments[qid].items()}
        assert set(grades)=={p['doc_id'] for p in pool},(qid,'incomplete pool judgments')
        assert all(type(g)==int and 0<=g<=3 for g in grades.values())
        assert all(v.get('reason','').strip() for v in judgments[qid].values())
        details[qid]={}
        for model in MODELS:
            r=load(f'{qid}_{model}.json');ranking=[p['doc_id'] for p in r['ranking']]
            m=evaluate(ranking,ranking,grades,10);m.pop('candidate_pooled_recall')
            m['precision_at_5']=evaluate(ranking,ranking,grades,5)['precision_at_k']
            m['anchor_rank_at_100']=ranking.index(q['anchor'])+1 if q['anchor'] in ranking else None
            # First pass is excluded from steady-state timing; two immediate repeats remain.
            for field in ['query_encoding_ms','dense_retrieval_ms','dense_total_ms']:
                m[field]=statistics.median(t[field] for t in r['timings'][1:])
            details[qid][model]=m;rows.append({'query_id':qid,'model':model,**m})
    keys=['precision_at_5','precision_at_k','ndcg_at_k','mrr_at_k','pooled_recall_at_k']
    aggregate={m:{key:statistics.mean(details[q['id']][m][key] for q in queries if details[q['id']][m][key] is not None) for key in keys} for m in MODELS}
    for model in MODELS:
        aggregate[model]['anchor_hit_at_100']=statistics.mean(details[q['id']][model]['anchor_rank_at_100'] is not None for q in queries)
        for field in ['query_encoding_ms','dense_retrieval_ms','dense_total_ms']:
            aggregate[model][field]=statistics.median(details[q['id']][model][field] for q in queries)
    rng=random.Random(20261023);uncertainty={}
    for key in ['precision_at_k','ndcg_at_k']:
        diffs=[details[q['id']]['qwen3'][key]-details[q['id']]['specter2'][key] for q in queries]
        samples=sorted(statistics.mean(rng.choices(diffs,k=len(diffs))) for _ in range(5000))
        uncertainty[key]={'qwen_minus_specter':statistics.mean(diffs),'query_bootstrap_95':[samples[124],samples[4874]],'qwen_wins':sum(d>1e-10 for d in diffs),'ties':sum(abs(d)<=1e-10 for d in diffs),'specter_wins':sum(d<-1e-10 for d in diffs)}
    sensitivity={str(th):{m:statistics.mean(sum(judgments[q['id']][x['doc_id']]['grade']>=th for x in load(f'{q["id"]}_{m}.json')['ranking'][:10])/10 for q in queries) for m in MODELS} for th in [1,2,3]}
    dump(OUT/'metrics.json',{'aggregate':aggregate,'per_query':details,'uncertainty':uncertainty,'precision_threshold_sensitivity':sensitivity})
    with (OUT/'metrics.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    lines=['# Qwen3 versus SPECTER2: dense vector search only','',
      'Both models searched the same **646,042-paper ML subset**, using ten previously fixed natural-language questions unchanged. Only dense rankings are evaluated. No BM25, RRF, reranker, recency adjustment, or query reformulation contributes to these results.','',
      '**Relevance judgments are provisional assistant assessments, not independent human validation.** Existing grades for identical query–paper pairs were retained with their original assessment depth (some used title and abstract openings). Newly retrieved papers received full-abstract assessment in shuffled pools without model/rank labels. Each paper records its assessment depth and reason. This is a small diagnostic set, not a representative benchmark.','',
      '## Aggregate results','',
      '| Model | P@5 | P@10 | nDCG@10 | MRR@10 | Pooled recall@10 | Anchor hit@100 |',
      '|---|---:|---:|---:|---:|---:|---:|']
    for model in MODELS:
        a=aggregate[model];lines.append('| '+model+' | '+' | '.join(f'{a[k]:.3f}' for k in keys+['anchor_hit_at_100'])+' |')
    lines+=['','### Interpretation','',
      f'On this set, Qwen returns **{aggregate["qwen3"]["precision_at_k"]*10:.1f} useful papers per ten**, versus **{aggregate["specter2"]["precision_at_k"]*10:.1f}** for SPECTER. Qwen has higher P@10 on six questions, ties on three, and loses one. It leads nDCG on eight questions, indicating better ordering of graded relevance within these pools.','',
      'The clearest precision gains are record removal (S04: 0.70 versus 0.20), counterfactual recourse (S07: 0.60 versus 0.00), and dataset distillation (S08: 0.50 versus 0.20). SPECTER wins sparse-subnetwork precision (S05: 0.50 versus 0.20) and has better ordering on the model-size question (S09).','',
      'Qwen is the stronger default for these natural-language questions, but **P@10 is still only 0.36** under the fixed useful-answer criterion. Both struggle with precise facets: most S01 confidence papers do not actually provide post-training probability calibration; most S09 papers discuss general scaling instead of the requested nonmonotonic error curve. This improvement does not mean relevance is solved.','',
      'Qwen CPU encoding is slower. The warmed vector database search takes roughly 13–15 ms for either collection here; most dense-search time is in the query encoder. Results do not establish superiority across all queries or compare against BM25/hybrid.']
    lines+=['','## Query-level results','','| Query | Qwen P@10 | SPECTER P@10 | Qwen nDCG@10 | SPECTER nDCG@10 |','|---|---:|---:|---:|---:|']
    for q in queries:
        a=details[q['id']];lines.append(f'| {q["id"]} | {a["qwen3"]["precision_at_k"]:.2f} | {a["specter2"]["precision_at_k"]:.2f} | {a["qwen3"]["ndcg_at_k"]:.3f} | {a["specter2"]["ndcg_at_k"]:.3f} |')
    lines+=['','## Timing and uncertainty','','| Model | CPU query encoding (ms) | Qdrant search (ms) | Dense total (ms) |','|---|---:|---:|---:|']
    for model in MODELS:lines.append('| '+model+' | '+' | '.join(f'{aggregate[model][k]:.1f}' for k in ['query_encoding_ms','dense_retrieval_ms','dense_total_ms'])+' |')
    lines+=['','Each query was run three times per model. Rankings were identical across repeats. Timing excludes the first pass, model loading, BM25, fusion and metadata. Values are medians across per-query two-repeat medians; models ran sequentially on this laptop, not under controlled hardware/cache conditions. The existing API also executes BM25 and fusion, but their outputs and times are excluded.','',
      'Paired query-bootstrap intervals (5,000 samples; seed 20261023) capture query variation only, not assessor uncertainty or query selection bias.']
    for key,v in uncertainty.items():lines.append(f'- Qwen − SPECTER {key}: {v["qwen_minus_specter"]:.3f}; 95% interval [{v["query_bootstrap_95"][0]:.3f}, {v["query_bootstrap_95"][1]:.3f}]; wins/ties/losses {v["qwen_wins"]}/{v["ties"]}/{v["specter_wins"]}.')
    lines+=['','Binary precision sensitivity: '+json.dumps(sensitivity)+'. Primary relevance threshold is grade ≥2.','',
      '## Protocol and metric definitions','',
      '- Fixed six categories: cs.CV, cs.LG, cs.CL, cs.AI, cs.NE, cs.RO; first submitted in 2012 or later. Both branches apply the existing corpus filter.','- Existing SPECTER2 ad-hoc query adapter versus Qwen3-Embedding-0.6B with its generation-manifest query instruction. Both query encoders run on CPU. Each uses its own compatible document embeddings.','- Cosine search; 100 candidates, top ten assessed, approximate HNSW ef=128. Both collections were green. Equal ef does not guarantee equal ANN recall; no exact-search ground truth was computed in this comparison.','- Engine source hashes are recorded and verified unchanged in manifest.json. Query text and criteria were frozen before retrieval.','- Shared judgment pool is the deduplicated union of both top-ten lists, shuffled with a fixed seed. All top-ten papers are judged. Grades: 0 irrelevant; 1 related/background or missing a required facet; 2 useful answer; 3 direct answer satisfying the need.','- P@k = count of grade≥2 results in top k / k. nDCG@10 uses gain 2^grade−1 and log2(rank+1) discount, normalized against the ideal ordering of the shared pool.','- MRR@10 is reciprocal rank of the first grade≥2 result, or zero if none is retrieved. Pooled recall@10 divides by all grade≥2 papers in the shared two-model pool; it is **not corpus recall**.','- Anchor hit@100 tests recovery of one previously selected example paper per query. It is diagnostic, not exhaustive ground truth. Anchors were not inserted into pools or promoted automatically.','',
      '## Query results and full abstracts','']
    for q in queries:
        qid=q['id'];pool=load(qid+'_pool.json')
        lines += [f'### {qid}: {q["query"]}','','**Criterion:** '+q['criterion'],'',f'**Example anchor:** https://arxiv.org/abs/{q["anchor"]}. Pool: {len(pool)} papers.','', '| Rank | Qwen3 | Grade | SPECTER2 | Grade |','|---|---|---:|---|---:|']
        runs={m:load(f'{qid}_{m}.json') for m in MODELS}
        for i in range(10):
            cells=[]
            for m in MODELS:
                pid=runs[m]['ranking'][i]['doc_id'];title=runs[m]['papers'][pid]['title'].replace('|',' / ').replace('\n',' ')
                cells += [f'[{title}](https://arxiv.org/abs/{pid})',str(judgments[qid][pid]['grade'])]
            lines.append(f'| {i+1} | '+' | '.join(cells)+' |')
        for i,p in enumerate(pool,1):
            j=judgments[qid][p['doc_id']]
            lines += ['',f'#### P{i}: {p["title"].replace(chr(10)," ")} — arXiv:{p["doc_id"]}','','**Abstract:** '+p['abstract'],'',f'**Grade {j["grade"]}:** {j["reason"]} ({j.get("origin","new assistant assessment")}; {j.get("depth","full abstract")}).']
    (OUT/'evaluation_report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'aggregate':aggregate,'uncertainty':uncertainty},indent=2))
    print(OUT/'evaluation_report.md')

if __name__=='__main__':{'collect':collect,'report':report}[sys.argv[1]]()
