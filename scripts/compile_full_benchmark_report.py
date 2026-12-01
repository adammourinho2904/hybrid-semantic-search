"""Compile saved retrieval evidence. Never turn missing relevance labels into negatives."""
from pathlib import Path
import sys, json, math, statistics, random, csv, hashlib, datetime
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from evaluation.metrics import evaluate
from scripts.evaluate_full_benchmark import OUT, METHODS, MODELS, FORMS, hashes, load, runpath
from scripts.qwen_subset_support import json_write

SYSTEMS=[('BM25','qwen3','bm25'),('Qwen dense','qwen3','dense'),('SPECTER dense','specter2','dense'),('BM25 + Qwen RRF','qwen3','hybrid'),('BM25 + SPECTER RRF','specter2','hybrid')]

def percentile(values,p):
    values=sorted(values);i=(len(values)-1)*p;lo=math.floor(i);hi=math.ceil(i)
    return values[lo]+(values[hi]-values[lo])*(i-lo)

def bootstrap(values):
    rng=random.Random(20261025)
    samples=[statistics.mean(rng.choices(values,k=len(values))) for _ in range(10000)]
    return [percentile(samples,.025),percentile(samples,.975)]

def clean(text):return str(text).replace('|','\\|').replace('\n',' ').strip()
def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(clean(x) for x in row)+' |' for row in rows])
def link(pid):return f'[arXiv:{pid}](https://arxiv.org/abs/{pid})'

def validate_metrics():
    # Independent algebra plus hand-worked binary precision/reciprocal rank.
    qrels={'a':3,'b':2,'c':1,'d':0};rank=['d','b','a','c']
    observed=evaluate(rank,rank,qrels,4)
    dcg=3/math.log2(3)+7/math.log2(4)+1/math.log2(5)
    idcg=7+3/math.log2(3)+1/math.log2(4)
    assert math.isclose(observed['ndcg_at_k'],dcg/idcg,rel_tol=1e-12)
    assert observed['precision_at_k']==.5 and observed['mrr_at_k']==.5
    assert evaluate(['d'],['d'],qrels,1)['precision_at_k']==0
    assert evaluate([],[],{'d':0},10)['ndcg_at_k'] is None
    assert evaluate(['a'],['a'],qrels,5)['precision_at_k']==.2
    return {'independent_ndcg':dcg/idcg,'implementation_ndcg':observed['ndcg_at_k'],'precision':.5,'mrr':.5,'short_results_denominator_checked':True,'zero_gain_ndcg_undefined_checked':True}

def main():
    frozen=load(OUT/'queries.frozen.json');manifest=load(OUT/'manifest.json')
    assert hashes()==manifest['source_hashes'],'Retrieval source changed'
    topics=frozen['topics'];selected=load(OUT/'first_result_assessment_pool.json')
    runs={};assessment={};coverage=[];all_papers=0;judged=0;first_rows=[];agreement=[]
    (OUT/'queries').mkdir(exist_ok=True)
    for t in topics:
        tid=t['id'];pool=load(OUT/'pools'/f'{tid}.json');j=load(OUT/'judgments'/f'{tid}.json');assessment[tid]=j
        ids={p['doc_id'] for p in pool['papers']}
        assert set(j)<=ids
        assert all(type(v['grade']) is int and 0<=v['grade']<=3 and v['reason'] for v in j.values())
        assert all(p['doc_id'] in j for p in selected[tid]['papers'])
        all_papers+=len(ids);judged+=len(j)
        coverage.append({'topic_id':tid,'pool_size':len(ids),'assessed':len(j),'pending':len(ids-set(j))})
        for form in FORMS:
            for model in MODELS:
                for mode in ('exact','ann'):
                    r=load(runpath(tid+'-'+form,model,mode));runs[tid,form,model,mode]=r
                    assert r['retrieval_corpus']['documents']==3215242
                    assert r['config']['dense_model']==model
                    assert all(len(items)>=20 for items in r['rankings'].values())
                    assert all(len({v['doc_id'] for v in items})==len(items) for items in r['rankings'].values())
                    for method,items in r['rankings'].items():
                        coverage[-1][f'{form}_{model}_{mode}_{method}_judged_at_10']=sum(x['doc_id'] in j for x in items[:10])
                exact=runs[tid,form,model,'exact'];ann=runs[tid,form,model,'ann']
                for k in (10,100):
                    e={x['doc_id'] for x in exact['rankings']['dense'][:k]};a={x['doc_id'] for x in ann['rankings']['dense'][:k]}
                    agreement.append({'topic_id':tid,'form':form,'model':model,'k':k,'overlap':len(e&a)/k})
            baseline=runs[tid,form,'qwen3','exact']['rankings']['bm25']
            assert all(runs[tid,form,m,mode]['rankings']['bm25']==baseline for m in MODELS for mode in ('exact','ann'))
        for mode in ('exact','ann'):
            for name,model,method in SYSTEMS:
                item=runs[tid,'natural',model,mode]['rankings'][method][0];label=j[item['doc_id']]
                first_rows.append({'topic_id':tid,'domain':t['domain'],'mode':mode,'system':name,'doc_id':item['doc_id'],'raw_score':item['score'],'grade':label['grade'],'useful':int(label['grade']>=2),'reason':label['reason']})

        # Full stored abstracts, fixed shuffled pool, origins disclosed only after papers.
        lines=[f'# {tid} | {t["domain"]} | {t["research_need"]}', '',f'Natural query: {t["natural_query"]}', '',f'Technical wording: {t["technical_query"]}', '', 'Required facets: '+'; '.join(t['required_facets']), '', 'Near misses: '+'; '.join(t['near_misses']), '',f'Pool: {len(pool["papers"])} papers. Full stored abstracts follow in a fixed shuffled order. Missing grades are pending, never negative.', '', '## Papers (shuffled)', '']
        labels={p['doc_id']:f'P{i}' for i,p in enumerate(pool['papers'],1)}
        for p in pool['papers']:
            lines.extend([f'### {labels[p["doc_id"]]} | arXiv:{p["doc_id"]} | {clean(p["title"])}', '',f'Date: {p["submitted_date"]}', '',f'Abstract: {p["abstract"]}', ''])
        for form in FORMS:
            for mode in ('exact','ann'):
                cols=[];values={}
                for name,model,method in SYSTEMS:
                    col=name;cols.append(col)
                    for rank,x in enumerate(runs[tid,form,model,mode]['rankings'][method][:20],1):values.setdefault(x['doc_id'],{})[col]=rank
                lines.extend([f'## {form} / {mode}: ranks in the top 20', '',table(['Paper']+cols,[[labels[p['doc_id']]]+[values.get(p['doc_id'],{}).get(col,'-') for col in cols] for p in pool['papers']]),''])
        (OUT/'queries'/f'eval_{tid}.md').write_text('\n'.join(lines))

    samples=load(OUT/'latency_samples.json')
    assert len(samples)==288 and len({(r['model'],r['topic_id'],r['repeat']) for r in samples})==288
    warm=[r for r in samples if not r['warmup']]
    assert len(warm)==240
    latency=[]
    for model in MODELS:
        group=[r for r in warm if r['model']==model];assert len(group)==120
        for field in ('bm25_ms','query_encoding_ms','dense_retrieval_ms','dense_total_ms','fusion_ms','hybrid_pipeline_ms','metadata_ms','comparison_total_ms','encoder_load_ms'):
            vals=[r['timings'][field] for r in group]
            latency.append({'model':model,'component':field,'samples':len(vals),'p50_ms':statistics.median(vals),'p95_ms':percentile(vals,.95)})
    aggregate=[]
    for mode in ('exact','ann'):
        for name,model,method in SYSTEMS:
            rr=[r for r in first_rows if r['mode']==mode and r['system']==name]
            aggregate.append({'mode':mode,'system':name,'useful_first_results':sum(r['useful'] for r in rr),'queries':24,'precision_at_1':statistics.mean(r['useful'] for r in rr),'threshold_ge_1':statistics.mean(r['grade']>=1 for r in rr),'threshold_ge_3':statistics.mean(r['grade']>=3 for r in rr)})
    comparisons=[]
    for mode in ('exact','ann'):
        def values(name):return {r['topic_id']:r['useful'] for r in first_rows if r['mode']==mode and r['system']==name}
        for left,right in [('Qwen dense','BM25'),('SPECTER dense','BM25'),('Qwen dense','SPECTER dense'),('BM25 + Qwen RRF','Qwen dense'),('BM25 + SPECTER RRF','SPECTER dense')]:
            a,b=values(left),values(right);diff=[a[t['id']]-b[t['id']] for t in topics]
            comparisons.append({'mode':mode,'left':left,'right':right,'difference':statistics.mean(diff),'bootstrap_95':bootstrap(diff),'wins':sum(d>0 for d in diff),'ties':sum(d==0 for d in diff),'losses':sum(d<0 for d in diff)})
    domain=[]
    for d in sorted({t['domain'] for t in topics}):
        for name,_,_ in SYSTEMS:
            rr=[r for r in first_rows if r['mode']=='exact' and r['system']==name and r['domain']==d]
            domain.append({'domain':d,'system':name,'useful':sum(r['useful'] for r in rr),'queries':len(rr)})

    same=load(OUT/'same_vector_audit.json') if (OUT/'same_vector_audit.json').exists() else None
    adapter=load(OUT/'specter_adapter_audit.json') if (OUT/'specter_adapter_audit.json').exists() else None
    result={'status':'relevance_evaluation_partial','protocol_deviation':'Full pooled top-10/top-20 abstract assessment is incomplete. Supplementary P@1 only is scored. No P@5/P@10/nDCG/MRR/recall estimates from unjudged documents.',
       'natural_topics':24,'text_queries':48,'api_main_calls':192,'diagnostic_api_calls':12,'latency_api_calls':288,'shared_pool_pairs':all_papers,'assessed_pairs':judged,'pending_pairs':all_papers-judged,'first_result_unique_assessed_pairs':sum(len(v['papers']) for v in selected.values()),
       'assessment':'Provisional single-assistant, full stored abstracts; no independent human gold. All grades/reasons retained. Grade >=2 useful.',
       'first_result_metrics':aggregate,'paired_p1_comparisons':comparisons,'first_result_per_query':first_rows,'domain_p1':domain,'ann_exact_agreement':agreement,'latency':latency,'pool_coverage':coverage,
       'metric_validation':validate_metrics(),'code_hashes_unchanged':hashes()==manifest['source_hashes'],
       'warm_top10_changes':{m:{k:sum(not r['top10_stable'][k] for r in warm if r['model']==m) for k in METHODS} for m in MODELS},
       'same_vector_audit_complete':same is not None and len(same['rows'])==96,'specter_adapter_audit':adapter}
    json_write(OUT/'engineering_and_p1_metrics.json',result)
    for name,rows in [('first_result_metrics',first_rows),('ann_agreement',agreement),('latency_metrics',latency),('assessment_coverage',coverage)]:
        with (OUT/(name+'.csv')).open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    json_write(OUT/'judgments.partial.json',assessment)

    lines=['# Full-corpus evaluation: BM25S, Qwen3 and SPECTER2', '', 'Run date: 25 October 2026. **Status: retrieval/engineering checks complete; relevance evaluation PARTIAL.**', '',
       'All requested retrieval configurations ran on the same 3,215,242 canonical papers. The 24 research needs were frozen with natural and technical wordings (48 strings); exact-title lookup was excluded. The API returned BM25, dense and equal-weight RRF for both encoders, in exact and approximate vector modes. BM25 is one identical baseline, so there are five unique systems.', '',
       '**The planned P@5, P@10, nDCG@10, MRR@10 and pooled recall are not available yet.** '+f'The shared top-20 pools contain {all_papers:,} topic–paper pairs; {judged:,} have full-abstract assistant assessments and {all_papers-judged:,} remain unjudged. Missing labels were not converted to irrelevant. This report therefore does not establish a top-ten relevance winner.', '',
       'A supplementary first-result assessment is complete: all '+str(result['first_result_unique_assessed_pairs'])+' unique first results across natural-language exact/ANN runs were read in model/rank-hidden, shuffled pools. Its P@1 below is provisional single-assistant judgment, not human gold. Each topic also has one independently inspected corpus-presence example; example status did not force a positive grade.', '',
       '## First-result relevance: provisional P@1', '', 'Grade 0 = unrelated; 1 = related but misses an essential facet; 2 = useful with partial detail; 3 = directly addresses the need. Useful means grade ≥2. Same topic labels score every method. This measures the first result only; it says nothing about all ten results.', '',
       table(['System','Exact useful / 24','Exact P@1','ANN useful / 24','ANN P@1'],[[name]+[x for mode in ('exact','ann') for a in aggregate if a['mode']==mode and a['system']==name for x in (a['useful_first_results'],f'{a["precision_at_1"]:.3f}')] for name,_,_ in SYSTEMS]), '',
       'In this first-result check, Qwen dense has more useful results than SPECTER dense, but it has not demonstrated an advantage over BM25. Qwen RRF matches BM25 in total useful first results while changing which topics succeed. This does not establish equality of their full top-ten rankings.', '',
       'Exact means relative to the stored float16 vector values, rather than the original full-precision encoder outputs. For RRF, exact/ANN describes its dense branch. These small, authored topics are a diagnostic suite, not real-user traffic.', '',
       '### Paired differences across 24 natural-language topics', '', 'Differences below use P@1. Intervals: 10,000 paired topic-bootstrap resamples, fixed seed 20261025. They capture variation across these topics only, not assessor error, query-author bias or corpus-wide uncertainty. No formal significance claim is made.', '',
       table(['Exact comparison (left − right)','Difference','95% bootstrap interval','Wins / ties / losses'],[[r['left']+' − '+r['right'],f'{r["difference"]:+.3f}',f'[{r["bootstrap_95"][0]:+.3f}, {r["bootstrap_95"][1]:+.3f}]',f'{r["wins"]} / {r["ties"]} / {r["losses"]}'] for r in comparisons if r['mode']=='exact']), '',
       '### Domain breakdown of exact P@1', '', 'Four topics per domain; descriptive counts only.', '',
       table(['Domain']+[s[0] for s in SYSTEMS],[[d]+[f'{next(r["useful"] for r in domain if r["domain"]==d and r["system"]==name)}/4' for name,_,_ in SYSTEMS] for d in sorted({t['domain'] for t in topics})]), '',
       '### Sensitivity to relevance threshold (exact first results)', '',table(['System','Grade ≥1','Grade ≥2','Grade =3'],[[a['system'],f'{a["threshold_ge_1"]:.3f}',f'{a["precision_at_1"]:.3f}',f'{a["threshold_ge_3"]:.3f}'] for a in aggregate if a['mode']=='exact']), '',
       '## Approximate versus exact vector search', '', 'Overlap measures neighbor retention, not semantic relevance. The main API calls encoded the identical query independently in eval mode. A separate diagnostic reuses one production-encoder vector for both Qdrant calls and checks bitwise equality of repeated encodings; see below.', '',
       table(['Wording','Encoder','Mean overlap@10','Minimum @10','Mean overlap@100'],[[form,model]+[f'{v:.3f}' for v in (statistics.mean(r['overlap'] for r in agreement if r['form']==form and r['model']==model and r['k']==10),min(r['overlap'] for r in agreement if r['form']==form and r['model']==model and r['k']==10),statistics.mean(r['overlap'] for r in agreement if r['form']==form and r['model']==model and r['k']==100))] for form in FORMS for model in MODELS]), '',
       'The predeclared engineering goal was mean overlap@10 ≥0.98. Qwen meets it for both wordings; SPECTER meets it for technical wording but falls slightly short on natural wording. This is a local target, not an industry guarantee. Keep exact and ANN relevance separate: losing a nearest neighbor does not prove losing a useful paper. Qwen had no top-ten neighbor loss on these queries, so approximation cannot explain its first-result relevance failures in this batch.', '']
    if same:
        sr=same['rows'];lines.extend([f'Same-vector diagnostic: {len(sr)}/96 checks saved; repeated encodings bitwise equal in {sum(r["repeat_bitwise_equal"] for r in sr)}; full top-100 rankings match original exact calls in {sum(r["matches_original_exact"] for r in sr)} and original ANN calls in {sum(r["matches_original_ann"] for r in sr)}. Vectors and hashes are retained under `query_vectors/` and `same_vector_audit.json`.', ''])
    else:lines.extend(['Same-vector audit: **not completed**; main-call overlap alone must not be described as a confirmed identical-vector experiment.', ''])
    if adapter:
        lines.extend([f'SPECTER activation audit: active adapter `{adapter["active_adapters"]}`; {len(adapter["query_adapter_forward_calls"])} adapter-module forward calls observed. Disabling the adapter in a separate evaluation-only instance changes the vector (cosine active versus disabled {adapter["cosine_active_vs_disabled"]:.4f}). This confirms the query adapter participates in inference; this run is not explained by a silently inactive adapter. Production behavior was unchanged. See `specter_adapter_audit.json`.', ''])
    lines.extend(['## Local CPU latency', '', 'Hardware: i5-1335U, 16 GB RAM, four PyTorch CPU threads. One encoder resident in the backend at a time; concurrency one; model-block order alternates; query order randomized. One warm-up pass was discarded, then five repeats ×24 natural queries =120 measured samples per encoder. Both models were cached locally/offline. The laptop was under memory pressure with swap in use; these are local observations, not hardware-normalized model speeds.', '',
       table(['Encoder','Component','p50 ms','p95 ms'],[[r['model'],r['component'],f'{r["p50_ms"]:.1f}',f'{r["p95_ms"]:.1f}'] for r in latency if r['component']!='encoder_load_ms']), '',
       'API calls execute BM25, query encoding, dense retrieval and fusion sequentially. `dense_total_ms` = encoding + vector lookup; `hybrid_pipeline_ms` = BM25 + dense total + fusion. `comparison_total_ms` additionally includes model/corpus preparation and metadata work, but excludes HTTP transport, JSON serialization and post-timer status bookkeeping. BM25 branch timings occur in mixed workload calls, not standalone BM25 requests. Model-switch load time is recorded separately in the raw samples and excluded from branch timings. Repeated-run top-ten changes are recorded in the metrics JSON.', '',
       '## Query-by-query first results', '', 'Numbers in brackets are provisional grades. Full abstracts, both wordings, exact/ANN top-20 rank tables and fixed shuffled pools are linked per topic. These topic files include unjudged papers; presence in a pool is not a relevance label.', ''])
    for t in topics:
        tid=t['id'];lines.extend([f'### {tid} — {t["research_need"]}', '',t['natural_query'], '',f'[Full pool, abstracts and rank tables](queries/eval_{tid}.md)', ''])
        rows=[]
        for name,model,method in SYSTEMS:
            r=runs[tid,'natural',model,'exact'];x=r['rankings'][method][0];pid=x['doc_id'];j=assessment[tid][pid]
            rows.append([name,link(pid),r['papers'][pid]['title'],j['grade'],j['reason']])
        lines.extend([table(['Exact system','Paper','Title','Grade','Reason'],rows),''])
    lines.extend(['## Separate diagnostics', '', 'These six queries are excluded from the 24-topic relevance averages. Broad queries have no single hidden interpretation. Typo queries retain their source intent. Out-of-scope queries are not assumed answerable just because retrieval returns papers. The current engine always returns neighbors; it has no tested abstention mechanism.', ''])
    diag=[]
    for d in frozen['diagnostics']:
        lines.extend([f'### {d["id"]}: {d["query"]}', ''])
        rows=[]
        for name,model,method in SYSTEMS:
            r=load(runpath(d['id'],model,'ann'));x=r['rankings'][method][0];pid=x['doc_id']
            rows.append([name,link(pid),r['papers'][pid]['title']])
        lines.extend([table(['System','First result','Title'],rows),''])
        for model in MODELS:
            r=load(runpath(d['id'],model,'ann'));diag.append({'diagnostic':d,'model':model,'rankings':r['rankings'],'papers':r['papers'],'timings':r['timings']})
    json_write(OUT/'diagnostics.json',diag)
    lines.extend(['## Reproducibility and limits', '',
       '- Retrieval source hashes match the frozen manifest. No encoder, index, ranking, weighting, query text or production source was changed. API requests save runs through the normal API database path; benchmark labels stay in separate files.',
       '- BM25 top-100 IDs and raw scores are identical across both model settings and exact/ANN calls for each of the 48 strings. Its 3,215,335 source rows are masked to 3,215,242 canonical final occurrences; both vector collections have 3,215,242 points.',
       '- Existing vector-ingestion audits supply artifact integrity evidence. This run checked health, counts, routing, metadata completeness and duplicate-free returned IDs; it did not repeat an exhaustive vector/source scan.',
       '- Qwen uses the pinned 0.6B model and document-compatible query instruction, last-token pooling, 1024-token limit; SPECTER uses the ad-hoc query adapter, CLS pooling and 512-token limit. BM25 uses its existing doubled-title text and full-corpus statistics. This compares deployed configurations, not architectures under identical training or context budgets.',
       '- RRF uses 100 candidates per branch, k=60, weights 1:1. No recency bonus or cross-encoder exists in this backend. ANN uses ef=128. Technical variants are standalone diagnostic runs, never inserted into the natural-query path.',
       '- Every main call returned at least 20 results per method. Full raw rankings/scores/configurations/provenance/timings are in `runs/`. Raw scores across methods are not comparable relevance probabilities.',
       '- Full top-ten relevance scoring is unfinished. Top-one assessment was added after collection as a supplementary check, with every topic/system included; it does not replace the predeclared primary nDCG@10. Technical-query relevance has not been assessed.',
       '- The assistant authored the queries and assessed abstracts; there is no independent assessor, full-text review or human agreement estimate. Some stored abstracts are incomplete. Read grade reasons and review borderline cases before making product decisions.',
       '- Do not combine these numbers with previous ML-subset reports or their differently pooled nDCG values. No corpus recall/MAP is claimed. Independent metric algebra checks passed, but no top-ten relevance metrics were computed on incomplete labels.', '',
       '## What remains to finish the planned quality evaluation', '',
       f'Assess the remaining {all_papers-judged:,} topic–paper pairs in the shared pools using the same 0–3 rubric. Then run the guarded scorer below; it refuses incomplete labels. Compute primary natural-query P@5/P@10/nDCG@10/MRR@10/Success@10 on shared labels, exact and ANN separately, with paired topic-bootstrap intervals. Report technical-wording results separately. Qualified human review should validate the provisional labels.', '',
       '```bash\n.venv/bin/python scripts/evaluate_full_benchmark.py score\n```', '',
       'Artifacts: `queries.frozen.json`, `manifest.json`, `environment.json`, `runs/`, `pools/`, `queries/eval_Txx.md`, `judgments/`, `judgments.partial.json`, `engineering_and_p1_metrics.json`, `first_result_metrics.csv`, `ann_agreement.csv`, `latency_metrics.csv`, `latency_samples.json`, `assessment_coverage.csv`, `same_vector_audit.json`, `query_vectors/`.', ''])
    (OUT/'evaluation_report.md').write_text('\n'.join(lines))
    json_write(OUT/'verification.json',{'compiled_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'source_hashes_unchanged':True,'main_calls':192,'bm25_rankings_and_scores_identical':True,'latency_samples':288,'warm_samples_per_encoder':120,'first_result_pairs_fully_assessed':result['first_result_unique_assessed_pairs'],'full_pool_assessment_complete':judged==all_papers,'same_vector_audit_complete':result['same_vector_audit_complete'],'metric_validation':result['metric_validation']})
    for r in coverage:print(r['topic_id'],'pool',r['pool_size'],'assessed',r['assessed'],'pending',r['pending'])
    print(OUT/'evaluation_report.md');print(OUT/'engineering_and_p1_metrics.json')

if __name__=='__main__':main()
