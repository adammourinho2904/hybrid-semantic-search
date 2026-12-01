"""Score saved query-side experiments without changing retrieval or judgments."""
import argparse
import collections
import csv
import datetime as dt
import hashlib
import json
import random
import statistics
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluation.metrics import evaluate
from scripts.evaluate_niche import write_json
from scripts.run_query_rewrite_pilot import coverages
from scripts.export_evaluation_pool import source_hashes
NAMES={'bm25':'Original BM25S','dense':'Original SPECTER2','hybrid':'Original hybrid RRF','rewrite_bm25':'Reformulated BM25S (diagnostic control)','rewrite_dense':'Reformulated SPECTER2','rewrite_hybrid':'Original BM25S + reformulated dense','rerank':'Reformulated hybrid + reranker'}

def interval(deltas):
    rng=random.Random(20261023)
    means=sorted(statistics.mean(rng.choices(deltas,k=len(deltas))) for _ in range(5000))
    return dict(mean_delta=statistics.mean(deltas),conditional_ci95=[means[125],means[4874]],wins=sum(d>1e-12 for d in deltas),ties=sum(abs(d)<=1e-12 for d in deltas),losses=sum(d<-1e-12 for d in deltas))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=ROOT/'reports/query_rewrite_pilot');a=p.parse_args();b=a.output
    load=lambda name:json.loads((b/name).read_text())
    definition=load('queries.frozen.json');pool=load('pool.json');manifest=load('manifest.json');provenance=load('assessment/provenance.json')
    if source_hashes()!=manifest['retrieval_sources']:raise ValueError('Retrieval sources changed since collection.')
    if hashlib.sha256((b/'judgments.csv').read_bytes()).hexdigest()!=provenance['judgments_sha256']:raise ValueError('Judgment provenance hash differs.')
    labels={tid:{} for tid in pool}
    for row in csv.DictReader((b/'judgments.csv').open()):
        tid,pid=row['query_id'],row['arxiv_id']
        if pid in labels[tid]:raise ValueError('Duplicate judgment')
        if row['grade'] not in ('0','1','2','3') or not row['reason'] or not row['assessor']:raise ValueError('Incomplete judgment')
        labels[tid][pid]=int(row['grade'])
    if any(set(labels[t])!=set(ids) for t,ids in pool.items()):raise ValueError('Unjudged or unexpected pooled paper.')
    rankings=load('reranked_rankings.json') if (b/'reranked_rankings.json').exists() else load('rankings.json')
    coverage=coverages(definition,rankings)
    per=[]
    for topic in definition['topics']:
        for mode,items in rankings[topic['id']].items():
            ids=[p['doc_id'] for p in items]
            if len(ids)!=len(set(ids)):raise ValueError('Duplicate candidate')
            r=evaluate(ids,ids[:100],labels[topic['id']],k=5)
            if r['provisional']:raise ValueError('Top five not fully judged')
            r.pop('candidate_pooled_recall',None)
            per.append(dict(query_id=topic['id'],mode=mode,**r))
    fields=['precision_at_k','ndcg_at_k','mrr_at_k','pooled_recall_at_k']
    aggregate={}
    for mode in next(iter(rankings.values())):
        rows=[r for r in per if r['mode']==mode]
        c=[coverage[tid][mode] for tid in coverage]
        aggregate[mode]=dict(queries=len(rows),**{f:statistics.mean(r[f] for r in rows) for f in fields},
            mean_known_positive_recall_at_100=statistics.mean(r['known_positive_recall_at_100'] for r in c),
            queries_with_known_positive_at_100=sum(r['at_least_one_known_positive_at_100'] for r in c),
            queries_with_known_positive_at_10=sum(r['known_positive_hit_at_10'] for r in c),
            known_positive_mrr_at_10=statistics.mean(r['known_positive_mrr_at_10'] for r in c),
            precision_threshold_sensitivity={str(t):statistics.mean(sum(labels[tid][r['doc_id']]>=t for r in rankings[tid][mode][:5])/5 for tid in rankings) for t in [1,2,3]})
    paired=[]
    for newer,baseline in [('rewrite_dense','dense'),('rewrite_hybrid','hybrid'),('rerank','rewrite_hybrid'),('rewrite_bm25','bm25'),('rewrite_dense','rewrite_bm25')]:
        if newer not in aggregate:continue
        for f in ['precision_at_k','ndcg_at_k']:
            by={(r['query_id'],r['mode']):r[f] for r in per}
            deltas=[by[t['id'],newer]-by[t['id'],baseline] for t in definition['topics']]
            paired.append(dict(comparison=newer+' minus '+baseline,metric=f,**interval(deltas)))
    result=dict(status='provisional_automated_pilot_complete',provenance=provenance,definition_sha256=manifest['definition_sha256'],quality_cutoff=5,candidate_cutoff=100,aggregate=aggregate,per_query=per,paired=paired,known_positive_coverage=coverage,notes=['All top-five papers graded from full canonical abstracts.','Known-positive recall covers only the 18 preselected positives, not all relevant arXiv papers.','Reformulations are hand-authored and topic-informed, not independent-user or automatic-rewriter evaluation.','No top10 precision or true corpus Recall@100 claimed.','The same assistant wrote queries and graded results; no independent human validation.'])
    write_json(b/'metrics.json',result)
    with (b/'per_query_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(per[0]));w.writeheader();w.writerows(per)
    manifest.update(status=result['status'],quality_judgments=sum(len(v) for v in labels.values()),quality_cutoff=5,assessment='assessment/provenance.json',results='report.md',completed_at=dt.datetime.now(dt.timezone.utc).isoformat(),retrieval_sources_unchanged=True)
    write_json(b/'manifest.json',manifest)
    for mode,values in aggregate.items():print(mode,json.dumps(values),flush=True)
if __name__=='__main__':main()
