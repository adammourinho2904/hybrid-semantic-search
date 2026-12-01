"""Score frozen existing judgments plus blinded novel abstract assessments."""
from pathlib import Path
from collections import Counter
import csv,hashlib,importlib.util,json,math,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.prepare_reformulation_assessment import methods
from evaluation.backend import paper_metadata
OUT=ROOT/'evaluation/reformulation_24_2026';OLD=ROOT/'evaluation/arxiv_benchmark_assessment_2026'
def readl(path):return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
def dump(name,value):(OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
def csvout(name,rows):
 with (OUT/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
spec=importlib.util.spec_from_file_location('frozen_metrics',OLD/'compute_metrics.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);module.selftest()
queries=json.loads((OUT/'queries.json').read_text());records={q['query_id']:json.loads((OUT/(q['query_id']+'.json')).read_text()) for q in queries};assert all('enhancement' in d for d in records.values())
old=readl(OLD/'judgments.jsonl');novel=readl(OUT/'novel_judgments.jsonl');grades={}
for row in old+novel:
 key=(row['query_id'],row['arxiv_id']);assert key not in grades,key
 assert type(row['grade']) is int and 0<=row['grade']<=3;grades[key]=row['grade']
for path in (OUT/'blind_novel').glob('*.json'):
 d=json.loads(path.read_text());assert all((d['query_id'],p['arxiv_id']) in grades for p in d['papers'])
MODES=['bm25','qwen','hybrid_qwen','reformulated_qwen','reformulated_hybrid'];KS=[1,5,10,20]
rows=[];results=[]
for q in queries:
 qid=q['query_id'];rankings=methods(records[qid]);pool=[g for (qid2,_),g in grades.items() if qid2==qid]
 for mode in MODES:
  hits=rankings[mode];ids=[x['doc_id'] for x in hits];assert len(ids)==len(set(ids))==20
  gs=[grades[qid,pid] for pid in ids]
  results.append({'query_id':qid,'mode':mode,'results':[{'rank':i,'arxiv_id':x['doc_id'],'raw_score':x['score']} for i,x in enumerate(hits,1)]})
  for threshold in [1,2,3]:
   row=dict(query_id=qid,group_id=q['group_id'],variant=q['variant'],mode=mode,threshold=threshold,pool_size=len(pool),pool_relevant=sum(g>=threshold for g in pool),judged_fraction=1)
   for k in KS:
    computed=module.metrics(gs,pool,k,threshold);row.update(computed)
    # Independently verify critical formulae against straightforward ranked-ID operations.
    hit_positions=[i for i,g in enumerate(gs[:k],1) if g>=threshold]
    assert abs(computed[f'P@{k}']-len(hit_positions)/k)<1e-12
    assert computed[f'RR@{k}']==(1/hit_positions[0] if hit_positions else 0)
    gains=lambda values:sum((2**value-1)/math.log2(i+1) for i,value in enumerate(values,1))
    ideal=gains(sorted(pool,reverse=True)[:k]);assert abs(computed[f'nDCG@{k}']-(gains(gs[:k])/ideal if ideal else 0))<1e-12
    R=sum(g>=threshold for g in pool);ap=sum(n/rank for n,rank in enumerate(hit_positions,1))/R if R else 0
    assert abs(computed[f'pooled_AP@{k}']-ap)<1e-12
    anchor_rank=ids.index(q['anchor_arxiv_id'])+1 if q['anchor_arxiv_id'] in ids else None
    row[f'anchor_Hit@{k}']=int(anchor_rank is not None and anchor_rank<=k)
    row[f'anchor_RR@{k}']=1/anchor_rank if anchor_rank is not None and anchor_rank<=k else 0
   rows.append(row)
csvout('per_query_metrics.csv',rows);dump('per_query_metrics.json',rows);(OUT/'results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in results))
metric_keys=[k for k in rows[0] if '@' in k];aggregates=[]
for variant in ['natural','expert','all']:
 for threshold in [1,2,3]:
  for mode in MODES:
   selected=[r for r in rows if r['mode']==mode and r['threshold']==threshold and (variant=='all' or r['variant']==variant)]
   aggregates.append(dict(variant=variant,threshold=threshold,mode=mode,queries=len(selected),**{k:float(np.mean([r[k] for r in selected])) for k in metric_keys}))
csvout('aggregate_metrics.csv',aggregates);dump('aggregate_metrics.json',aggregates)
# E/N wording stays together when resampling the twelve topics.
paired=[];rng=np.random.default_rng(42);samples=rng.integers(0,12,(10000,12));groups=sorted({q['group_id'] for q in queries})
for variant in ['natural','expert','all']:
 for baseline,comparison in [('qwen','reformulated_qwen'),('hybrid_qwen','reformulated_hybrid')]:
  for key in ['P@10','nDCG@10','RR@10','pooled_Recall@20']:
   differences=[];querydiffs=[]
   for group in groups:
    subset=[r for r in rows if r['threshold']==2 and r['group_id']==group and (variant=='all' or r['variant']==variant)]
    delta=np.mean([r[key] for r in subset if r['mode']==comparison])-np.mean([r[key] for r in subset if r['mode']==baseline]);differences.append(delta)
   for q in queries:
    if variant!='all' and variant!=q['variant']:continue
    subset={r['mode']:r for r in rows if r['threshold']==2 and r['query_id']==q['query_id']}
    querydiffs.append(subset[comparison][key]-subset[baseline][key])
   ds=np.array(differences);lo,hi=np.quantile(ds[samples].mean(axis=1),[.025,.975])
   paired.append(dict(variant=variant,baseline=baseline,comparison=comparison,metric=key,delta=float(ds.mean()),ci95_low=float(lo),ci95_high=float(hi),wins=sum(x>1e-10 for x in querydiffs),ties=sum(abs(x)<=1e-10 for x in querydiffs),losses=sum(x< -1e-10 for x in querydiffs)))
csvout('paired_comparisons.csv',paired)
# Compare fresh original-query outputs with the historical benchmark for stability.
historical=readl(ROOT/'evaluation/arxiv_benchmark_2026/results.jsonl');overlaps=[]
for q in queries:
 for mode in MODES[:3]:
  old_ids=[x['arxiv_id'] for x in next(r for r in historical if r['query_id']==q['query_id'] and r['mode']==mode)['results']]
  ids=[x['doc_id'] for x in methods(records[q['query_id']])[mode]]
  overlaps.append({'query_id':q['query_id'],'mode':mode,'same_order':ids==old_ids,'overlap_at20':len(set(ids)&set(old_ids))/20})
csvout('baseline_stability.csv',overlaps)
outcomes=[]
for q in queries:
 d=records[q['query_id']];e=d['enhancement'];rewrite=e.get('reformulation',e)
 outcomes.append(dict(query_id=q['query_id'],variant=q['variant'],status=e['status'],reason=e.get('reason',''),original_query=q['query_text'],reformulated_query=rewrite.get('reformulated_query',q['query_text']),rewrite_ms=rewrite.get('latency_ms',0),cache_hit=rewrite.get('cache_hit',False),model_version=rewrite.get('model_version',''),usage=rewrite.get('usage',{}),original_run_id=d['baseline']['id'],assisted_run_id=e.get('run',{}).get('id')))
dump('rewrite_outcomes.json',outcomes);csvout('rewrite_outcomes.csv',outcomes)
success=[o for o in outcomes if o['status']=='rewritten'];conditional=[]
for variant in ['natural','expert','all']:
 ids={o['query_id'] for o in success if variant=='all' or o['variant']==variant}
 for mode in MODES:
  selected=[r for r in rows if r['threshold']==2 and r['query_id'] in ids and r['mode']==mode]
  conditional.append(dict(variant=variant,mode=mode,queries=len(selected),**{k:float(np.mean([r[k] for r in selected])) if selected else None for k in metric_keys}))
csvout('successful_rewrites_only.csv',conditional)
md=paper_metadata(sorted({pid for _,pid in grades}));evidence=['# Newly assessed papers for reformulation evaluation','','Original query and complete abstracts; provisional AI grades; no mode/rank information used in the grading input.','']
for q in queries:
 subset=[j for j in novel if j['query_id']==q['query_id']]
 if not subset:continue
 evidence.extend(['## '+q['query_id']+' | '+q['query_text'],''])
 for j in subset:
  p=md[j['arxiv_id']];evidence.extend(['### arXiv:'+j['arxiv_id']+' | '+p['title'],'',f"Grade: {j['grade']}/3 | Confidence: {j['confidence']}",'',j['rationale'],'','Abstract: '+p['abstract'],''])
(OUT/'novel_judgments_full_abstracts.md').write_text('\n'.join(evidence))
# All retrieved metadata exported once per query-paper pair for independent re-evaluation.
papers=[]
for q in queries:
 ids={x['doc_id'] for items in methods(records[q['query_id']]).values() for x in items}
 for pid in sorted(ids):papers.append({'query_id':q['query_id'],'arxiv_id':pid,**md[pid]})
(OUT/'retrieved_papers.jsonl').write_text(''.join(json.dumps(p,ensure_ascii=False)+'\n' for p in papers))
full=['# Retrieved papers and full abstracts — reformulation evaluation','','All five methods, top 20 each; one paper entry per query, deduplicated by arXiv ID. AI judgments are provisional.','']
for q in queries:
 qid=q['query_id'];rankings=methods(records[qid]);ids=sorted({x['doc_id'] for items in rankings.values() for x in items})
 full+=['## '+qid+' | '+q['query_text'],'','| arXiv ID | bm25 | qwen | hybrid_qwen | reformulated_qwen | reformulated_hybrid |','|---|---:|---:|---:|---:|---:|']
 for pid in ids:
  ranks=[next((str(i) for i,x in enumerate(rankings[mode],1) if x['doc_id']==pid),'-') for mode in MODES]
  full.append('| '+pid+' | '+' | '.join(ranks)+' |')
 for pid in ids:
  p=md[pid];full+=['','### arXiv:'+pid+' | '+p['title'],'','Authors: '+p['authors'],'','Original submission: '+str(p['submitted_date']),'',f'Grade: {grades[qid,pid]}/3','','Abstract: '+p['abstract']]
(OUT/'retrieved_papers_full_abstracts.md').write_text('\n'.join(full)+'\n')
latency=[]
for name,values in [('rewrite_attempt',[o['rewrite_ms'] for o in outcomes]),('successful_uncached_rewrite',[o['rewrite_ms'] for o in success if not o['cache_hit']]),('original_comparison',[d['baseline']['timings']['comparison_total_ms'] for d in records.values()]),('additional_assisted_pipeline_success',[d['enhancement']['run']['timings']['assisted_pipeline_ms'] for d in records.values() if d['enhancement']['status']=='rewritten'])]:
 a=np.array(values);latency.append(dict(scope=name,n=len(values),median_ms=float(np.median(a)),p95_ms=float(np.quantile(a,.95)),mean_ms=float(np.mean(a))))
csvout('latency_summary.csv',latency)
validation=dict(queries=24,topics=12,modes=MODES,returned_results_per_mode=20,judged_coverage=1,old_judgments_reused=len(old),new_abstract_assessments=len(novel),expanded_query_paper_pool=len(grades),outcome_counts=dict(Counter(o['status'] for o in outcomes)),fallback_reasons=dict(Counter(o['reason'] for o in outcomes if o['status']!='rewritten')),baseline_lists_unchanged=sum(x['same_order'] for x in overlaps),baseline_lists_checked=len(overlaps),metric_selftests=True,independent_formula_crosschecks=True,judgment_provenance='Frozen prior AI labels plus primary AI assessment of new full abstracts. No independent human judgments.')
dump('validation.json',validation)
# Report prose deliberately leaves quality conclusions to the measured tables below.
lines=['# Gemini reformulation evaluation — existing 24-query benchmark','','**Completed all 24 existing queries against the current production reformulation system. No quota exhaustion occurred and no key rotation was used.** These are provisional AI-judged development-set results, not independent human ground truth.','','## Setup','','The 12 research topics each have expert (E) and natural (N) wording. All runs use the full 3,215,242-paper corpus, Qwen3, 100 candidates per retriever, HNSW ef 128, RRF k=60, equal weights, top 20, no filters, relevance sorting, recency off. Existing embeddings, retrieval implementation, rewrite prompt, validation guards and three-second deadline were unchanged during evaluation. Gemini receives only the original query and fixed system instruction, never anchors, benchmark topic descriptions, expected answers or relevance labels.','','The original API search runs first; its stored run ID is passed to `/api/reformulate-search`. Rewritten-dense results are the actual saved assisted dense candidates. AI-assisted hybrid combines original BM25 candidates with rewritten dense candidates. For failures, both reformulated variants use their original counterparts, reflecting the deployed fallback. No rewritten-BM25 diagnostic was run.','','## Completion and quota','','| Outcome | Count |','|---|---:|']
for status,count in validation['outcome_counts'].items():lines.append(f'| {status} | {count} |')
for reason,count in validation['fallback_reasons'].items():lines.append(f'| Fallback: {reason} | {count} |')
lines+=['','Successful provider outputs and provenance are in `rewrite_outcomes.json`; failed attempts were not retried or hand-corrected. All generated responses were saved/checkpointed. There were no unchanged responses among completed attempts.','', '## Primary end-to-end results','', 'Binary relevance is grade ≥2; nDCG uses graded gains `2^grade−1`. Every returned top-20 paper has a judgment. Each table uses the same expanded pool for every method within a query. MRR is mean reciprocal rank, MAP is mean per-query pooled AP.']
primary_keys=['P@10','nDCG@10','RR@10','pooled_Recall@20','pooled_AP@10','Success@10','anchor_Hit@10']
for variant in ['natural','expert','all']:
 lines += ['','### '+variant.capitalize(),'','| Method | P@10 | nDCG@10 | MRR@10 | Pooled R@20 | Pooled MAP@10 | Success@10 | Anchor hit@10 |','|---|---:|---:|---:|---:|---:|---:|---:|']
 for a in aggregates:
  if a['variant']==variant and a['threshold']==2:lines.append('| '+a['mode']+' | '+' | '.join(f'{a[k]:.3f}' for k in primary_keys)+' |')
lines+=['','## Paired before/after differences','','95% percentile bootstrap intervals resample 12 topics with E/N kept together in the combined view (10,000 samples, seed 42). These intervals reflect topic sampling, not uncertainty in AI labels.','','| Wording | Comparison | Metric | Delta | 95% interval | Wins / ties / losses |','|---|---|---|---:|---|---|']
for p in paired:lines.append(f"| {p['variant']} | {p['comparison']} vs {p['baseline']} | {p['metric']} | {p['delta']:+.3f} | [{p['ci95_low']:+.3f}, {p['ci95_high']:+.3f}] | {p['wins']} / {p['ties']} / {p['losses']} |")
lines+=['','## Query-level results and exact reformulations','','P@10 and nDCG@10 below use original Qwen → reformulated Qwen and original hybrid → assisted hybrid respectively. Full metrics at every cutoff are exported separately.','','| Query | Outcome | Dense P@10 | Hybrid P@10 | Dense nDCG@10 | Hybrid nDCG@10 |','|---|---|---:|---:|---:|---:|']
for q in queries:
 subset={r['mode']:r for r in rows if r['query_id']==q['query_id'] and r['threshold']==2};o=next(x for x in outcomes if x['query_id']==q['query_id'])
 def cell(a,b,k):return f"{subset[a][k]:.3f} → {subset[b][k]:.3f}"
 lines.append('| '+q['query_id']+' | '+(o['status']+(': '+o['reason'] if o['reason'] else ''))+' | '+' | '.join([cell('qwen','reformulated_qwen','P@10'),cell('hybrid_qwen','reformulated_hybrid','P@10'),cell('qwen','reformulated_qwen','nDCG@10'),cell('hybrid_qwen','reformulated_hybrid','nDCG@10')])+' |')
for o in outcomes:lines+=['','### '+o['query_id'],'','Original: '+o['original_query'],'','Used: '+o['reformulated_query'],'','Outcome: '+o['status']+('; '+o['reason'] if o['reason'] else '')]
lines+=['','## All metrics and cutoffs','','`per_query_metrics.csv/json` and `aggregate_metrics.csv/json` include cutoffs 1, 5, 10, 20 and binary thresholds ≥1, ≥2, ≥3: precision, pooled recall, pooled F1, graded nDCG, reciprocal rank/MRR, success rate, pooled AP/MAP, normalized AP, and anchor hit/reciprocal rank. `successful_rewrites_only.csv` reports the conditional 19-query comparison alongside its matched originals; it must not replace the 24-query end-to-end result.','','## Latency','','| Scope | n | Median ms | p95 ms | Mean ms |','|---|---:|---:|---:|---:|']
for row in latency:lines.append(f"| {row['scope']} | {row['n']} | {row['median_ms']:.1f} | {row['p95_ms']:.1f} | {row['mean_ms']:.1f} |")
lines+=['','Rewrite latency includes provider request or cache lookup/validation. Additional assisted-pipeline latency includes rewrite, extra query encoding, dense retrieval, fusion and metadata work; it is additional work after the original results are ready. The original comparison timing bundles the original three retrieval modes. These are component timings, not isolated HTTP timings or concurrent-load throughput. No additional requests were made to measure cached latency.','','## Judgment coverage and comparability','',f"Reused all {len(old):,} frozen prior query–paper AI labels, unchanged. Read and graded all {len(novel)} newly encountered full abstracts against their original query, with shuffled inputs that omitted retrieval modes/ranks/scores. Total expanded pool: {len(grades):,} judged query–paper pairs. Relevance grades: 3 directly satisfies central need and constraints; 2 substantially useful with a secondary omission; 1 adjacent background; 0 wrong problem. New assessments are primary same-system AI judgments, without an independent human audit.",'',f"Fresh original-query lists exactly matched {validation['baseline_lists_unchanged']}/{validation['baseline_lists_checked']} corresponding historical top-20 lists. See `baseline_stability.csv`.",'','Pooled recall/AP use all judged relevant papers in the old pool plus newly retrieved papers; they are not full-corpus recall/AP. nDCG ideal gains also use this expanded common pool. Therefore compare methods inside this report; absolute pooled recall/AP or nDCG values may differ from the older report because the denominator/ideal pool grew. New unjudged papers were not silently treated as irrelevant. Existing assessed pools include historical SPECTER results, but no SPECTER retrieval was rerun in this Qwen reformulation experiment.','','## Files','','- `G01E.json` … `G12N.json`: exact original and enhancement responses, configurations, raw candidates and provenance.\n- `manifest.json`: frozen source hashes and model/configuration metadata.\n- `novel_judgments.jsonl`, `blind_novel/`, `novel_judgments_full_abstracts.md`: all new evidence and rationales.\n- `retrieved_papers.jsonl` and `retrieved_papers_full_abstracts.md`: full metadata/abstracts and per-method ranks for all retrieved query–paper pairs.\n- `results.jsonl`: top-20 ranks/raw scores for all five methods.\n- Metric CSV/JSON files, paired comparisons, latency, baseline stability, validation.','','## Limitations','','This reuses an already inspected development set with only 12 independent topics; it is not a held-out benchmark. Rewriting occurred once per query under the production deadline, so generation variability and day-to-day provider reliability are not measured. AI relevance grades are provisional, particularly for adjacent methods and domain-transfer claims. No default-on recommendation should rely on aggregate scores alone: inspect per-query losses and semantic drift.']

# Readable full primary metric table complements the exhaustive CSV/JSON exports.
lines+=['','## Metrics at every primary cutoff (grade ≥2)','','| Wording | Method | k | P@k | Pooled R@k | Pooled F1@k | nDCG@k | MRR@k | Success@k | Pooled MAP@k | Normalized MAP@k | Anchor hit@k |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for a in aggregates:
 if a['threshold']!=2:continue
 for k in KS:
  keys=[f'P@{k}',f'pooled_Recall@{k}',f'pooled_F1@{k}',f'nDCG@{k}',f'RR@{k}',f'Success@{k}',f'pooled_AP@{k}',f'AP_normalized@{k}',f'anchor_Hit@{k}']
  lines.append('| '+a['variant']+' | '+a['mode']+' | '+str(k)+' | '+' | '.join(f'{a[key]:.3f}' for key in keys)+' |')
lines+=['','## Relevance-threshold sensitivity','','Graded nDCG is unchanged across binary thresholds; precision, recall, reciprocal rank and AP depend on the relevance threshold.','','| Wording | Method | Relevant grade | P@10 | MRR@10 | Pooled R@20 | Pooled MAP@10 |','|---|---|---|---:|---:|---:|---:|']
for a in aggregates:
 if a['threshold']==2:continue
 lines.append('| '+a['variant']+' | '+a['mode']+' | ≥'+str(a['threshold'])+' | '+' | '.join(f'{a[key]:.3f}' for key in ['P@10','RR@10','pooled_Recall@20','pooled_AP@10'])+' |')
conclusion=['## Findings and recommendation','',
'On this development set, reformulation improves natural-language retrieval substantially: dense P@10 rises from 0.367 to 0.650 and assisted-hybrid P@10 from 0.317 to 0.525, including all fallback queries. Natural dense nDCG@10 rises from 0.444 to 0.653; hybrid rises from 0.412 to 0.558. Natural dense P@10 wins/ties/losses are 6/4/2; hybrid is 8/4/0. Gains are uneven, not universal.','',
'Expert queries already perform well. Expert dense P@10 falls from 0.800 to 0.767 and nDCG@10 from 0.787 to 0.748. Expert hybrid P@10 changes from 0.858 to 0.867, but nDCG@10 falls from 0.838 to 0.812, showing that a small precision increase does not guarantee better placement of the strongest papers.','',
'Across all 24 queries, dense P@10 improves from 0.583 to 0.708 and hybrid from 0.588 to 0.696. Keep reformulation optional, show the exact rewrite, and preserve the original results. These findings support offering reformulation for conversational research needs; they do not support blindly rewriting expert terminology.','',
'## Rewrite inspection and operational findings','',
'''- **G05E: clear meaning error.** The original `rank one model editing` became `methods for ranking model editing techniques`. Rank-one parameter updates and ranking techniques are different tasks. Shape validation accepted this; semantic fidelity is not guaranteed by valid JSON.
- **G11N: unsupported restriction.** The rewrite specifies submarine cables even though the original allows an ordinary long-distance internet cable. It also proposes particular sensing mechanisms. This may exclude valid terrestrial approaches.
- **G01N: interpretation risk.** The rewrite explicitly introduces over-smoothing into a question about distant-node information loss. This is a plausible related explanation, but can redirect retrieval toward a different graph-network limitation.
- **G09N: narrowing risk.** Vectorization is introduced as a requirement although the original asks for locating drawings and making structured searchable records; vectorization is one possible route, not the only one.
- **Validation fallbacks:** G02N and G10N were rejected by the literal negation guard. G02N contains `never ends`, which describes an unbounded conversation and is not a prohibition to preserve verbatim. The stored failure reason alone does not prove the provider changed the meaning; rejected raw responses are not retained.
- **Runtime fallbacks:** G02E and G08N hit the production three-second deadline; G04E returned `invalid_or_unavailable_response`. These attempts remained original-query results and were included in all end-to-end metrics.
- No prompt changes, manual rewrites, retries, key rotations, longer deadlines or new relevance-driven tuning were applied during this run. Any fixes should be a separately versioned experiment.''','',
'The next implementation improvement should preserve technical identifiers such as rank-one and avoid unjustified domain restrictions, while replacing the overly broad negation check with constraint-aware validation. Retest such changes separately; no backend behavior was modified as part of this evaluation.','']
lines[4:4]=conclusion

(OUT/'evaluation_report.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(validation,indent=2))
for a in aggregates:
 if a['threshold']==2:print(a['variant'],a['mode'],'P10',round(a['P@10'],3),'nDCG10',round(a['nDCG@10'],3),'MRR10',round(a['RR@10'],3),'R20',round(a['pooled_Recall@20'],3))
