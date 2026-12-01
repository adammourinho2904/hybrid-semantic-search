"""Compute metrics from newly assessed blind pools; never modify source export."""
from pathlib import Path
import json, csv, math, hashlib, itertools
from datetime import datetime, timezone
import numpy as np
ROOT=Path(__file__).resolve().parent
SRC=ROOT.parent/'arxiv_benchmark_2026'
MODES=['bm25','specter','qwen','hybrid_specter','hybrid_qwen']
KS=[1,5,10,20]
def readl(p): return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def dump(name,obj): (ROOT/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
def csvout(name,rows):
 with (ROOT/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def metrics(grades,pool,k,threshold=2):
 b=[int(g>=threshold) for g in grades[:k]]; R=sum(g>=threshold for g in pool); hits=sum(b)
 p=hits/k; r=hits/R if R else 0
 dcg=sum((2**g-1)/math.log2(i+2) for i,g in enumerate(grades[:k]))
 idcg=sum((2**g-1)/math.log2(i+2) for i,g in enumerate(sorted(pool,reverse=True)[:k]))
 numerator=sum(sum(b[:i+1])/(i+1) for i,v in enumerate(b) if v)
 ap=numerator/R if R else 0
 ap_norm=numerator/min(R,k) if R else 0
 return {f'P@{k}':p,f'pooled_Recall@{k}':r,f'pooled_F1@{k}':2*p*r/(p+r) if p+r else 0,f'nDCG@{k}':dcg/idcg if idcg else 0,f'RR@{k}':next((1/(i+1) for i,v in enumerate(b) if v),0),f'Success@{k}':int(hits>0),f'pooled_AP@{k}':ap,f'AP_normalized@{k}':ap_norm}
def selftest():
 m=metrics([0,3,2],[3,2,0],3)
 assert abs(m['P@3']-2/3)<1e-12 and m['pooled_Recall@3']==1 and m['RR@3']==.5
 assert abs(m['pooled_AP@3']-(.5+2/3)/2)<1e-12
 assert metrics([3,2,0],[3,2,0],3)['nDCG@3']==1
 assert all(v==0 for v in metrics([0],[0],1).values())
 # Independent loop-based check over random lists, including zero relevant pools.
 rng=np.random.default_rng(91)
 for _ in range(200):
  pool=rng.integers(0,4,40).tolist(); grades=[pool[i] for i in rng.choice(40,20,replace=False)]
  for t in [1,2,3]:
   for k in KS:
    m=metrics(grades,pool,k,t); total=sum(x>=t for x in pool); count=0; accum=0; rr=0; dcg=0
    for rank,g in enumerate(grades[:k],1):
     dcg+=(2**g-1)/math.log2(rank+1)
     if g>=t:
      count+=1; accum+=count/rank
      if not rr: rr=1/rank
    ideal=sum((2**g-1)/math.log2(i+2) for i,g in enumerate(sorted(pool,reverse=True)[:k]))
    assert abs(m[f'P@{k}']-count/k)<1e-12
    assert abs(m[f'pooled_AP@{k}']-(accum/total if total else 0))<1e-12
    assert abs(m[f'nDCG@{k}']-(dcg/ideal if ideal else 0))<1e-12 and m[f'RR@{k}']==rr
 return True

def main():
 selftest()
 queries=json.loads((SRC/'queries.json').read_text()); results=readl(SRC/'results.jsonl'); papers=readl(SRC/'papers.jsonl')
 qmap={q['query_id']:q for q in queries}; grades={}; judgments=[]
 for q in queries:
  qid=q['query_id']; mapping=json.loads((SRC/'blind_id_maps'/f'{qid}.json').read_text()); inverse={v:k for k,v in mapping.items()}
  rows=readl(ROOT/f'judgments_{qid}.jsonl'); assert len(rows)==len(mapping),(qid,len(rows),len(mapping))
  assert {x['paper_label'] for x in rows}==set(inverse)
  assert len({x['paper_label'] for x in rows})==len(rows)
  for x in rows:
   assert x['query_id']==qid and type(x['grade']) is int and 0<=x['grade']<=3 and len(x['rationale'])>15 and x['confidence'] in ['high','medium','low'],x
   y=dict(x,arxiv_id=inverse[x['paper_label']]); judgments.append(y); grades[qid,y['arxiv_id']]=y['grade']
 assert len(judgments)==len(papers)==1276
 (ROOT/'judgments.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in judgments))
 rows=[]
 for result in results:
  qid=result['query_id']; q=qmap[qid]; gs=[grades[qid,p['arxiv_id']] for p in result['results']]; pool=[x['grade'] for x in judgments if x['query_id']==qid]
  assert len(gs)==20 and [x['rank'] for x in result['results']]==list(range(1,21))
  for t in [1,2,3]:
   row=dict(query_id=qid,group_id=q['group_id'],variant=q['variant'],mode=result['mode'],threshold=t,pool_size=len(pool),pool_relevant=sum(g>=t for g in pool),judged_fraction=1.)
   for k in KS: row.update(metrics(gs,pool,k,t))
   for k in [1,5,10,20]:
    rank=next((p['rank'] for p in result['results'] if p['arxiv_id']==q['anchor_arxiv_id']),None)
    row[f'anchor_Hit@{k}']=int(rank is not None and rank<=k); row[f'anchor_RR@{k}']=1/rank if rank is not None and rank<=k else 0
   rows.append(row)
 csvout('per_query_metrics.csv',rows); dump('per_query_metrics.json',rows)
 keys=[k for k in rows[0] if '@' in k]; aggregates=[]
 for variant in ['expert','natural','all']:
  for t in [1,2,3]:
   for mode in MODES:
    selected=[r for r in rows if r['mode']==mode and r['threshold']==t and (variant=='all' or r['variant']==variant)]
    aggregates.append(dict(variant=variant,threshold=t,mode=mode,queries=len(selected),zero_relevant_pools=sum(r['pool_relevant']==0 for r in selected),**{k:float(np.mean([r[k] for r in selected])) for k in keys}))
 csvout('aggregate_metrics.csv',aggregates); dump('aggregate_metrics.json',aggregates)
 # Paired topic-cluster bootstrap. E/N stay together in combined view.
 contrasts=[]; rng=np.random.default_rng(42); samples=rng.integers(0,12,size=(10000,12))
 for variant in ['expert','natural','all']:
  for a,b in itertools.combinations(MODES,2):
   for key in ['P@10','nDCG@10','RR@10','pooled_Recall@20']:
    differences=[]
    for group in sorted({q['group_id'] for q in queries}):
     def val(mode): return np.mean([r[key] for r in rows if r['group_id']==group and r['threshold']==2 and r['mode']==mode and (variant=='all' or r['variant']==variant)])
     differences.append(val(b)-val(a))
    ds=np.array(differences); lo,hi=np.quantile(ds[samples].mean(axis=1),[.025,.975])
    contrasts.append(dict(variant=variant,baseline=a,comparison=b,metric=key,delta=float(ds.mean()),ci95_low=float(lo),ci95_high=float(hi),topics=12,bootstrap_resamples=10000))
 csvout('paired_bootstrap.csv',contrasts)
 timings=list(csv.DictReader((SRC/'latencies.csv').open())); latency=[]
 for mode in MODES:
  field='bm25_ms' if mode=='bm25' else 'hybrid_pipeline_ms' if mode.startswith('hybrid') else 'dense_total_ms'
  a=np.array([float(r[field]) for r in timings if r['mode']==mode and r['status']=='ok'])
  latency.append(dict(mode=mode,scope=field,n=len(a),median_ms=float(np.median(a)),p95_ms=float(np.quantile(a,.95)),mean_ms=float(a.mean())))
 csvout('latency_summary.csv',latency)
 overlaps=[]
 for q in queries:
  sets={r['mode']:{p['arxiv_id'] for p in r['results'][:10]} for r in results if r['query_id']==q['query_id']}
  for a,b in itertools.combinations(MODES,2): overlaps.append(dict(query_id=q['query_id'],mode_a=a,mode_b=b,overlap_at10=len(sets[a]&sets[b])/10,jaccard_at10=len(sets[a]&sets[b])/len(sets[a]|sets[b])))
 csvout('ranking_overlap.csv',overlaps)
 robustness=[]
 for group in sorted({q['group_id'] for q in queries}):
  for mode in MODES:
   e=next(r for r in rows if r['group_id']==group and r['mode']==mode and r['threshold']==2 and r['variant']=='expert')
   n=next(r for r in rows if r['group_id']==group and r['mode']==mode and r['threshold']==2 and r['variant']=='natural')
   robustness.append(dict(group_id=group,mode=mode,**{key+'_natural_minus_expert':n[key]-e[key] for key in keys}))
 csvout('wording_robustness.csv',robustness)
 # Audit-friendly full evidence without modifying the original blinded source pools.
 evidence=['# Newly graded papers: full abstract evidence','', 'AI judgments; see rubric and report for limits.','']
 paper_lookup={(p['query_id'],p['arxiv_id']):p for p in papers}
 for q in queries:
  evidence += ["## "+q['query_id']+" | "+q['query_text'],'']
  for j in sorted((j for j in judgments if j['query_id']==q['query_id']),key=lambda j:int(j['paper_label'][1:])):
   p=paper_lookup[j['query_id'],j['arxiv_id']]
   evidence += [f"### {j['paper_label']} | arXiv:{j['arxiv_id']} | {p['title']}",'',f"Grade: {j['grade']} / 3; confidence: {j['confidence']}",'',j['rationale'],'', 'Abstract: '+p['abstract_full'],'']
 (ROOT/'judged_papers_full_abstracts.md').write_text('\n'.join(evidence))

 dump('validation.json',dict(query_count=24,mode_records=120,assessed_pairs=len(judgments),judged_coverage=1.,duplicate_labels=0,metric_selftests=True,provenance='New blind AI assessments; no previous grades imported',confidence_counts={c:sum(x['confidence']==c for x in judgments) for c in ['high','medium','low']},grade_counts={str(g):sum(x['grade']==g for x in judgments) for g in range(4)}))
 lines=['# arXiv benchmark: newly assessed retrieval evaluation','', '**Provisional AI relevance judgments; not independent human ground truth.** All 1,276 exported query–paper pairs were read and graded against their own query, using shuffled pools without modes/ranks during grading. Prior evaluation grades were not reused. Retrieval and embeddings were not changed or rerun.','', '## Design and relevance rubric','', '24 queries represent 12 research problems, each with expert and natural-language wording. Five modes use the same indexed corpus and production defaults. Each list contains 20 results. Grades: 3 directly answers the specific need; 2 substantially useful; 1 adjacent/background; 0 irrelevant. Primary binary relevance is grade ≥2. Sensitivity thresholds ≥1 and ≥3 are also exported. Judgments use the complete supplied abstract; they cannot establish full-text claims. Assessors are AI agents from the same system, not independent human judges.','', '## Primary results','']
 for variant in ['natural','expert','all']:
  lines += [f'### {variant.capitalize()} wording'+(' (E/N averaged within the 12 topics)' if variant=='all' else ''),'','| Mode | P@5 | P@10 | nDCG@10 | MRR@10 | Success@10 | pooled Recall@20 | pooled MAP@10 | Anchor hit@10 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
  for a in aggregates:
   if a['variant']==variant and a['threshold']==2:
    lines.append('| '+a['mode']+' | '+' | '.join(f'{a[k]:.3f}' for k in ['P@5','P@10','nDCG@10','RR@10','Success@10','pooled_Recall@20','pooled_AP@10','anchor_Hit@10'])+' |')
  lines+=['']
 lines += ['## Metrics at every cutoff (grade ≥2)','','AP below uses the pooled map_cut denominator. All values are macro averages; MRR is average RR.','','| Wording | Mode | k | P@k | pooled R@k | pooled F1@k | nDCG@k | MRR@k | Success@k | pooled MAP@k | Anchor hit@k |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 for v in ['natural','expert','all']:
  for m in MODES:
   a=next(a for a in aggregates if a['variant']==v and a['mode']==m and a['threshold']==2)
   for k in KS:
    lines.append('| '+v+' | '+m+' | '+str(k)+' | '+' | '.join(f"{a[f'{key}@{k}']:.3f}" for key in ['P','pooled_Recall','pooled_F1','nDCG','RR','Success','pooled_AP','anchor_Hit'])+' |')
 lines+=['']
 lines += ['## Per-query precision at 10','','| Query | BM25 | SPECTER | Qwen | Hybrid SPECTER | Hybrid Qwen |','|---|---:|---:|---:|---:|---:|']
 for q in queries:
  lines.append('| '+q['query_id']+' | '+' | '.join(f"{next(r for r in rows if r['query_id']==q['query_id'] and r['mode']==m and r['threshold']==2)['P@10']:.2f}" for m in MODES)+' |')
 lines += ['','### Exact query wording','']
 for q in queries: lines += ['- **'+q['query_id']+'**: '+q['query_text']]
 lines += ['']
 lines+=['## Paired uncertainty','', 'Percentile 95% intervals from 10,000 paired topic bootstrap samples (seed 42). Combined-view resampling keeps expert/natural pairs together. Only 12 topics: intervals are descriptive, not a general proof of superiority; no multiplicity-adjusted significance claim. Full pairwise contrasts are in `paired_bootstrap.csv`.','', '| Wording | Comparison vs BM25 | Metric | Delta | 95% CI |','|---|---|---|---:|---|']
 for c in contrasts:
  if c['baseline']=='bm25' and c['metric'] in ['P@10','nDCG@10']:
   lines.append(f"| {c['variant']} | {c['comparison']} | {c['metric']} | {c['delta']:+.3f} | [{c['ci95_low']:+.3f}, {c['ci95_high']:+.3f}] |")
 lines+=['','## Threshold sensitivity','','| Wording | Mode | P@10 (≥1) | P@10 (≥2) | P@10 (≥3) |','|---|---|---:|---:|---:|']
 for v in ['natural','expert']:
  for m in MODES: lines.append('| '+v+' | '+m+' | '+' | '.join(f"{next(a for a in aggregates if a['variant']==v and a['mode']==m and a['threshold']==t)['P@10']:.3f}" for t in [1,2,3])+' |')
 lines+=['','## Latency','','Cached original export measurements; three repeats per query, 72 observations per mode. Internal timings exclude shared metadata/status and HTTP overhead. Dense includes query encoding and vector lookup. Hybrid includes BM25+dense+fusion. These are not isolated standalone HTTP mode measurements. Full bundled HTTP timings remain in the original export report.','','| Mode | Timing scope | Median ms | P95 ms |','|---|---|---:|---:|']
 for a in latency: lines.append(f"| {a['mode']} | {a['scope']} | {a['median_ms']:.1f} | {a['p95_ms']:.1f} |")
 lines+=['','## Definitions and limits','','Metrics are macro-averaged over queries; expert and natural subsets each contain 12 topics. Cutoffs 1,5,10,20 and thresholds 1,2,3 are available in the JSON/CSV files. MRR is the average of per-query RR, MAP the average of per-query AP.','', '- Precision@k = number of grade≥threshold results in top k / k.','- Pooled Recall@k = that number / relevant documents in this query’s union of five top20 lists. Pooled F1 uses that precision and pooled recall. These are not corpus recall or corpus F1.','- Pooled AP@k = sum of precision at each relevant rank ≤k divided by all relevant papers in the pool (the map_cut convention). AP_normalized@k additionally uses min(k, relevant pool size) as denominator. Neither is untruncated corpus MAP.','- nDCG@k uses gain 2^grade−1 and log2(rank+1) discount, normalized against the ideal ordering of this query’s full judged pool. Binary threshold sensitivity does not change graded nDCG.','- RR@k = reciprocal rank of first relevant hit within cutoff, or zero. Success@k = any relevant hit.','- Anchor hit/RR are known-item diagnostics calculated separately from relevance; all 12 anchors are indexed. An anchor miss does not imply all retrieved papers are irrelevant.','- Empty relevant pools yield binary metrics zero and are counted in aggregate files. An all-zero graded pool yields nDCG zero.','- Judgment coverage is 100% of exported pools and returned top20. No unjudged document is silently labeled irrelevant.','', 'True corpus recall, full-ranking MAP, R-precision beyond rank20, calibrated classification accuracy/AUC, and ANN recall against exact vector search cannot be established from these top20 exports. Their absence is a data limitation, not a zero score. No reranker or three-way fusion exists in this export.','', 'The benchmark intentionally contains niche problems and expert terminology; it is a small, curated workload, not a representative sample of all users. Anchor-informed query construction and pooled candidate selection can bias results. AI grading and query wording differences remain sources of uncertainty. Human auditing of the saved rationale/grades is recommended before consequential model-selection decisions.','', '## Files and reproducibility','','- `judgments.jsonl`: all grades, blind labels, arXiv IDs, confidence and per-paper evidence rationale.','- `per_query_metrics.csv` / `.json`: every query/mode/threshold metric at every cutoff.','- `aggregate_metrics.csv` / `.json`: expert, natural, overall macro averages.','- `paired_bootstrap.csv`: pairwise topic-cluster confidence intervals.','- `ranking_overlap.csv`: top10 overlap and Jaccard for all method pairs. `wording_robustness.csv`: natural-minus-expert paired differences.','- `latency_summary.csv`, `validation.json`, `rubric.md`, `compute_metrics.py`.','- Original full abstracts and exact rankings remain unchanged in `../arxiv_benchmark_2026/`.','']
 (ROOT/'evaluation_report.md').write_text('\n'.join(lines))
 dump('assessment_manifest.json',dict(completed_utc=datetime.now(timezone.utc).isoformat(),assessment_type='AI title/full-abstract judgments, provisional',previous_labels_reused=False,rankings_hidden_during_primary_grading=True,primary_assessors={'grade_g01_g04':['G01','G02','G03','G04'],'grade_g05_g08':['G05','G06','G07','G08'],'grade_g09_g12':['G09','G10','G11','G12']},audit='Root agent fixed 24-item spot assessment; same AI system, not human agreement',rubric_sha256=hashlib.sha256((ROOT/'rubric.md').read_bytes()).hexdigest(),judgment_sha256=hashlib.sha256((ROOT/'judgments.jsonl').read_bytes()).hexdigest(),runtime_numpy=np.__version__,thresholds=[1,2,3],cutoffs=KS,bootstrap_seed=42,bootstrap_resamples=10000))
 hashes={str(p.relative_to(SRC)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [SRC/'papers.jsonl',SRC/'results.jsonl',SRC/'queries.json',SRC/'latencies.csv',SRC/'arxiv_hybrid_benchmark_2026.zip']}
 dump('source_hashes.json',hashes)
 print(json.dumps({'assessed_pairs':len(judgments),'report':str(ROOT/'evaluation_report.md'),'metric_rows':len(rows)},indent=2))
if __name__=='__main__': main()
