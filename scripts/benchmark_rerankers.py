"""Controlled reranking of fully judged, frozen Qwen-hybrid top20 candidates.
No Qdrant calls, new judgments, query reformulation, candidate injections, or source edits.
"""
from pathlib import Path
import argparse,csv,gc,hashlib,importlib.util,json,statistics,sys,time
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluation.reranker import Reranker,MODEL_SPECS
SRC=ROOT/'evaluation/arxiv_benchmark_2026'
ASSESS=ROOT/'evaluation/arxiv_benchmark_assessment_2026'
OUT=ROOT/'reports/final_phase_reranker'

def readl(path):return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
def write(path,data):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n');temp.replace(path)
def source_hashes():return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [SRC/'queries.json',SRC/'results.jsonl',SRC/'papers.jsonl',ASSESS/'judgments.jsonl']}

def collect(name,repeats):
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/f'{name}.json').exists():
        saved=json.loads((OUT/f'{name}.json').read_text())
        assert saved['source_hashes']==source_hashes() and saved['repeats']==repeats
        print('Already complete:',name,flush=True);return
    torch.set_num_threads(4)
    queries=json.loads((SRC/'queries.json').read_text());results=readl(SRC/'results.jsonl')
    papers={(p['query_id'],p['arxiv_id']):{'title':p['title'],'abstract':p['abstract_full']} for p in readl(SRC/'papers.jsonl')}
    grades={(p['query_id'],p['arxiv_id']):p['grade'] for p in readl(ASSESS/'judgments.jsonl')}
    source=source_hashes();started=time.perf_counter();model=Reranker(name)
    first=queries[0];model.score(first['query_text'],[papers[first['query_id'],next(r for r in results if r['query_id']==first['query_id'] and r['mode']=='hybrid_qwen')['results'][0]['arxiv_id']]])
    load_ms=(time.perf_counter()-started)*1000
    progress=OUT/f'{name}.progress.json'
    records=[]
    if progress.exists():
        checkpoint=json.loads(progress.read_text());assert checkpoint['source_hashes']==source and checkpoint['model']==model.provenance and checkpoint['repeats']==repeats
        records=checkpoint['records']
    for query in queries:
        qid=query['query_id']
        if any(r['query_id']==qid for r in records):continue
        raw=next(r for r in results if r['query_id']==qid and r['mode']=='hybrid_qwen')
        candidates=[{'doc_id':p['arxiv_id'],'score':p['raw_score']} for p in raw['results']]
        assert len(candidates)==20 and all((qid,p['doc_id']) in grades for p in candidates)
        metadata={p['doc_id']:papers[qid,p['doc_id']] for p in candidates}
        timings=[];rankings=[]
        for repeat in range(repeats):
            tick=time.perf_counter();ranked=model.rerank(query['query_text'],candidates,metadata);timings.append((time.perf_counter()-tick)*1000)
            rankings.append([p['doc_id'] for p in ranked])
        assert all(r==rankings[0] for r in rankings)
        assert set(rankings[0])=={p['doc_id'] for p in candidates}
        records.append({'query_id':qid,'variant':query['variant'],'group_id':query['group_id'],'input_ids':[p['doc_id'] for p in candidates], 'ranked':ranked,'latencies_ms':timings})
        write(progress,{'source_hashes':source,'model':model.provenance,'repeats':repeats,'records':records})
        print(name,qid,f'{statistics.median(timings):.0f}ms',flush=True)
    assert source_hashes()==source
    write(OUT/f'{name}.json',{'source_hashes':source,'model':model.provenance,'load_and_warmup_ms':load_ms,'repeats':repeats,'records':records,'threads':4,'candidates':20,'scope':'rerank same frozen original-query hybrid_qwen top20; existing provisional AI qrels'})

def report():
    spec=importlib.util.spec_from_file_location('existing_metrics',ASSESS/'compute_metrics.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    queries=json.loads((SRC/'queries.json').read_text());qmap={q['query_id']:q for q in queries}
    results=readl(SRC/'results.jsonl');judgments=readl(ASSESS/'judgments.jsonl');labels={(j['query_id'],j['arxiv_id']):j['grade'] for j in judgments}
    rows=[];models={}
    for mode in ['bm25','qwen','hybrid_qwen']:
        models[mode]=[(r['query_id'],[p['arxiv_id'] for p in r['results']]) for r in results if r['mode']==mode]
    artifacts={p.stem:json.loads(p.read_text()) for p in OUT.glob('*.json') if p.stem in MODEL_SPECS}
    for name,data in artifacts.items():
        assert data['source_hashes']==source_hashes()
        models[name]=[(r['query_id'],[p['doc_id'] for p in r['ranked']]) for r in data['records']]
    for mode,rankings in models.items():
        for qid,ids in rankings:
            pool=[j['grade'] for j in judgments if j['query_id']==qid]
            for threshold in [1,2,3]:
                row={'mode':mode,'query_id':qid,'variant':qmap[qid]['variant'],'group_id':qmap[qid]['group_id'],'threshold':threshold}
                for k in [1,5,10,20]:row.update(m.metrics([labels[qid,pid] for pid in ids],pool,k,threshold))
                row['anchor_Hit@10']=int(qmap[qid]['anchor_arxiv_id'] in ids[:10]);rows.append(row)
    aggregate=[]
    keys=[k for k in rows[0] if '@' in k]
    for variant in ['natural','expert','all']:
        for threshold in [1,2,3]:
            for mode in models:
                selected=[r for r in rows if r['mode']==mode and r['threshold']==threshold and (variant=='all' or r['variant']==variant)]
                aggregate.append({'variant':variant,'threshold':threshold,'mode':mode,**{k:float(np.mean([r[k] for r in selected])) for k in keys}})
    rng=np.random.default_rng(42);samples=rng.integers(0,12,(10000,12));contrasts=[]
    for variant in ['natural','expert','all']:
        for mode in artifacts:
            for metric in ['P@10','nDCG@10','RR@10']:
                ds=[]
                for group in sorted({q['group_id'] for q in queries}):
                    def mean(mode):return np.mean([r[metric] for r in rows if r['mode']==mode and r['group_id']==group and r['threshold']==2 and (variant=='all' or r['variant']==variant)])
                    ds.append(mean(mode)-mean('hybrid_qwen'))
                ds=np.array(ds);lo,hi=np.quantile(ds[samples].mean(axis=1),[.025,.975]);contrasts.append({'variant':variant,'mode':mode,'metric':metric,'delta':float(ds.mean()),'ci95':[float(lo),float(hi)]})
    for name,data in [('per_query_metrics',rows),('aggregate_metrics',aggregate),('paired_bootstrap',contrasts)]:
        write(OUT/f'{name}.json',data)
        with (OUT/f'{name}.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    lines=['# Cross-encoder viability on the local CPU','',
    'Controlled experiment: each reranker reorders exactly the same 20 papers from the frozen Qwen-hybrid ranking for each of 24 queries. No new retrieval, query rewriting, title promotion, or judgment generation. All candidate papers already have provisional AI title/abstract relevance grades. These are development-set diagnostics, not a new held-out test or human ground truth.','',
    'The candidate set is fixed, so Recall@20 and candidate coverage cannot improve here. This tests ordering only; it does not establish the benefit of reranking 50/100 candidates. The reranker reads the original query and title+abstract, truncated to a joint 512 tokens. All models run CPU float32, four Torch threads, batch size eight.','']
    for variant in ['natural','expert','all']:
        lines += ['## '+variant.capitalize(),'','| Method | P@10 | nDCG@10 | MRR@10 | Pooled R@20 | MAP@10 |','|---|---:|---:|---:|---:|---:|']
        for r in aggregate:
            if r['variant']==variant and r['threshold']==2:lines.append('| '+r['mode']+' | '+' | '.join(f'{r[k]:.3f}' for k in ['P@10','nDCG@10','RR@10','pooled_Recall@20','pooled_AP@10'])+' |')
    lines += ['','## Warm reranking latency','','Additional to retrieval; excludes model loading, metadata fetching, and HTTP. Three repeats per query when repeats=3. Baseline retrieval timings in the older report were measured on a different run and must not be added as an end-to-end measured result.','','| Model | Revision | Observations | Median ms | P95 ms | Load + warmup ms |','|---|---|---:|---:|---:|---:|']
    for name,data in artifacts.items():
        times=[t for r in data['records'] for t in r['latencies_ms']]
        lines.append(f'| {name} | {data["model"]["revision"]} | {len(times)} | {np.median(times):.1f} | {np.quantile(times,.95):.1f} | {data["load_and_warmup_ms"]:.1f} |')
    lines += ['','## Paired deltas versus unchanged Qwen hybrid','','12-topic paired percentile bootstrap, 10,000 resamples, seed 42. E/N remain together in the combined view. No multiplicity-adjusted significance claims.','','| Wording | Model | Metric | Delta | 95% CI |','|---|---|---|---:|---|']
    for c in contrasts:lines.append(f'| {c["variant"]} | {c["mode"]} | {c["metric"]} | {c["delta"]:+.3f} | [{c["ci95"][0]:+.3f}, {c["ci95"][1]:+.3f}] |')
    lines += ['','## Interpretation limits','','- Scores use the existing complete judged pool as the nDCG/recall denominator; only the hybrid top20 candidates are reranked.','- All returned candidates are judged; no unknown paper was assigned grade 0.','- Thresholds1/2/3 and cutoffs 1/5/10/20 are exported in the JSON files.','- Model scores are raw logits, not calibrated probabilities.','- Original benchmark artifacts remain unchanged, verified by SHA-256.','- Compare quality and measured latency before enabling a reranker by default.','']
    lines += ['## Deployment recommendation','',
    'Keep the original Qwen hybrid as the default. BGE base is functional but its approximately ten-second median extra CPU cost for twenty candidates is hard to justify for its small observed nDCG gain. MiniLM-L6 is viable as an optional refinement: it costs approximately 1.5 seconds and improves natural-query nDCG/first-hit ranking here, but loses some expert-query precision. The combined nDCG improvements for both include zero in their paired intervals. TinyBERT is fast but reduces combined nDCG. No reranker is established as universally better by these provisional development-set results.','',
    'BGE uses one retained warm observation per query (24), including the first two queries measured in the initial three-repeat pilot; the full initial pilot is preserved separately. MiniLM and TinyBERT use three repeats per query (72 each). P95 values from these small samples are descriptive.','',
    'Reproduce with `scripts/benchmark_rerankers.py collect --model <name> --repeats <n>`, then `report`. Use repeats=1 for the saved BGE run and repeats=3 for the other saved runs. Do not run model benchmarks simultaneously.','',
    'Model references: [BGE base](https://huggingface.co/BAAI/bge-reranker-base), [MiniLM-L6 cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2). These are pair-scoring models; they do not replace document embeddings.','']
    (OUT/'evaluation_report.md').write_text('\n'.join(lines))
    print(OUT/'evaluation_report.md')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['collect','report']);p.add_argument('--model',choices=list(MODEL_SPECS),default='bge_base');p.add_argument('--repeats',type=int,default=3);a=p.parse_args()
    collect(a.model,a.repeats) if a.action=='collect' else report()
