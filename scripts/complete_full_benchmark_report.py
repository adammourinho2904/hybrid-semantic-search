"""Final shared-qrel report. Requires every pool, tail and typo candidate assessed."""
from pathlib import Path
import sys,json,math,statistics,hashlib,datetime,shutil,csv,random
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.evaluate_full_benchmark import OUT,hashes,load,runpath,MODELS,FORMS
from scripts.benchmark_assessment import assessment
from scripts.compile_full_benchmark_report import SYSTEMS,table,link,validate_metrics
from scripts.qwen_subset_support import json_write
from evaluation.metrics import evaluate

METRICS=['precision_at_5','precision_at_k','ndcg_at_k','mrr_at_k','success_at_10','pooled_recall_at_k']
HEADERS=['P@5','P@10','nDCG@10','MRR@10','Success@10','Pooled recall@10']
COMPARISONS=[('Qwen dense','BM25'),('SPECTER dense','BM25'),('Qwen dense','SPECTER dense'),('BM25 + Qwen RRF','BM25'),('BM25 + SPECTER RRF','BM25'),('BM25 + Qwen RRF','Qwen dense'),('BM25 + SPECTER RRF','SPECTER dense')]

def reference_metrics(ids,grades,k=10,threshold=2):
    """Independent explicit scorer, with no missing-label-to-zero conversion."""
    top=ids[:k];assert all(pid in grades for pid in top)
    useful=[grade>=threshold for grade in grades.values()]
    hits=[(i,grades[pid]>=threshold) for i,pid in enumerate(top,1)]
    positives=sum(useful);matched=sum(yes for _,yes in hits)
    ideal=sorted([2**g-1 for g in grades.values()],reverse=True)[:k]
    idcg=sum(g/math.log2(i+1) for i,g in enumerate(ideal,1))
    dcg=sum((2**grades[pid]-1)/math.log2(i+1) for i,pid in enumerate(top,1))
    return {'precision_at_k':matched/k,'ndcg_at_k':dcg/idcg if idcg else None,
      'mrr_at_k':next((1/i for i,yes in hits if yes),0),'success_at_10':int(matched>0),
      'pooled_recall_at_k':matched/positives if positives else None}

def equal(a,b):return a is b if a is None or b is None else math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-12)
def fmt(value):return 'undefined' if value is None else f'{value:.3f}'
def mean(values):
    valid=[v for v in values if v is not None]
    return statistics.mean(valid) if valid else None
def csv_write(path,rows):
    with path.open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def run_validation():
    hand=validate_metrics();rng=random.Random(20261025)
    for _ in range(100):
        grades={str(i):rng.randrange(4) for i in range(25)}
        ranking=rng.sample(list(grades),rng.randrange(0,26))
        for k in (5,10):
            for threshold in (1,2,3):
                a=evaluate(ranking,ranking,grades,k,threshold);b=reference_metrics(ranking,grades,k,threshold)
                for key in ('precision_at_k','ndcg_at_k','pooled_recall_at_k'):assert equal(a[key],b[key]),(key,a,b)
                assert equal(a['mrr_at_k'] if a['mrr_at_k'] is not None else 0,b['mrr_at_k'])
    return {'hand_worked':hand,'random_cases':100,'cutoffs':[5,10],'thresholds':[1,2,3],'zero_positive_mrr_policy':0,'zero_gain_ndcg_policy':'undefined'}

def main():
    manifest=load(OUT/'manifest.json');assert hashes()==manifest['source_hashes']
    assert digest(OUT/'queries.frozen.json')==manifest['query_sha256']
    frozen=load(OUT/'queries.frozen.json');topics=frozen['topics'];topic_order=[t['id'] for t in topics]
    metrics=load(OUT/'metrics.json');assert metrics['status']=='provisional_assistant_assessment'
    rows=metrics['per_query'];assert len(rows)==576
    all_j={};paper_maps={};coverage=[];evidence={};tail_rows=[];grade_counts={str(i):0 for i in range(4)}
    for t in topics:
        tid=t['id'];_,papers,j=assessment(tid);all_j[tid]=j;paper_maps[tid]=papers
        core=load(OUT/'pools'/f'{tid}.json');tail=load(OUT/'tail_samples'/f'{tid}.json')
        core_ids={p['doc_id'] for p in core['papers']};tail_ids={p['doc_id'] for p in tail['papers']}
        coverage.append({'topic_id':tid,'domain':t['domain'],'core_top20_pairs':len(core_ids),'tail_pairs':len(tail_ids),'diagnostic_additions':len(papers)-len(core_ids)-len(tail_ids),'assessed':len(j),'pending':0})
        evidence[tid]={pid:{'grade':v['grade'],'reason':v['reason'],'depth':v['depth'],'abstract_sha256':hashlib.sha256(papers[pid]['abstract'].encode()).hexdigest()} for pid,v in j.items()}
        for v in j.values():grade_counts[str(v['grade'])]+=1
        for pid in tail_ids:tail_rows.append({'topic_id':tid,'doc_id':pid,'grade':j[pid]['grade'],'useful':int(j[pid]['grade']>=2),'reason':j[pid]['reason']})
    assert sum(r['assessed'] for r in coverage)==metrics['assessed_topic_paper_pairs']
    counts={key:sum(r[key] for r in coverage) for key in ('core_top20_pairs','tail_pairs','diagnostic_additions','assessed')}
    assert counts['core_top20_pairs']+counts['tail_pairs']+counts['diagnostic_additions']==counts['assessed']
    # Verify every actual reported metric with independently implemented arithmetic.
    for r in rows:
        data=load(runpath(r['topic_id']+'-'+r['form'],r['model'],r['mode']))
        ranking=[x['doc_id'] for x in data['rankings'][r['method']]];grades={pid:j['grade'] for pid,j in all_j[r['topic_id']].items()}
        ref=reference_metrics(ranking,grades);ref['precision_at_5']=reference_metrics(ranking,grades,5)['precision_at_k']
        assert r['judged_at_k']==10 and r['coverage_at_k']==1 and not r['provisional']
        for k,v in ref.items():assert equal(r[k],v),(r['topic_id'],r['form'],r['mode'],r['model'],r['method'],k,r[k],v)
    unique=[]
    for r in rows:
        matches=[name for name,model,method in SYSTEMS if (r['model'],r['method'])==(model,method)]
        if matches:unique.append({**r,'system':matches[0]})
    assert len(unique)==480
    groups={}
    for form in FORMS:
        for mode in ('exact','ann'):
            for name,_,_ in SYSTEMS:
                rr=sorted([r for r in unique if (r['form'],r['mode'],r['system'])==(form,mode,name)],key=lambda r:r['topic_id'])
                assert len(rr)==24;groups[form,mode,name]=rr
    aggregate=[{'form':form,'mode':mode,'system':name,'topics':len(rr),**{k:mean([r[k] for r in rr]) for k in METRICS},'undefined_ndcg_topics':sum(r['ndcg_at_k'] is None for r in rr)} for (form,mode,name),rr in groups.items()]
    # The same topic resamples preserve pairing for every system and every metric.
    indices=np.random.default_rng(20261025).integers(0,24,size=(10000,24))
    paired=[]
    for form in FORMS:
        for mode in ('exact','ann'):
            for left,right in COMPARISONS:
                aa=groups[form,mode,left];bb=groups[form,mode,right]
                for metric in METRICS:
                    assert [r['topic_id'] for r in aa]==[r['topic_id'] for r in bb]
                    valid=[i for i in range(24) if aa[i][metric] is not None and bb[i][metric] is not None]
                    diffs=np.array([aa[i][metric]-bb[i][metric] for i in valid])
                    if len(valid)==24:boot=diffs[indices].mean(axis=1)
                    elif valid:boot=diffs[np.random.default_rng(20261025).integers(0,len(valid),size=(10000,len(valid)))].mean(axis=1)
                    else:boot=None
                    paired.append({'form':form,'mode':mode,'left':left,'right':right,'metric':metric,'topics':len(valid),'difference':float(diffs.mean()) if len(valid) else None,
                      'ci_low':float(np.quantile(boot,.025)) if boot is not None else None,'ci_high':float(np.quantile(boot,.975)) if boot is not None else None,
                      'wins':int(np.sum(diffs>1e-12)),'ties':int(np.sum(np.abs(diffs)<=1e-12)),'losses':int(np.sum(diffs< -1e-12))})
    thresholds=[]
    for form in FORMS:
        for mode in ('exact','ann'):
            for name,model,method in SYSTEMS:
                for threshold in (1,2,3):
                    ss=[]
                    for t in topics:
                        r=load(runpath(t['id']+'-'+form,model,mode));ranking=[x['doc_id'] for x in r['rankings'][method]]
                        ss.append(reference_metrics(ranking,{pid:v['grade'] for pid,v in all_j[t['id']].items()},threshold=threshold))
                    thresholds.append({'form':form,'mode':mode,'system':name,'threshold':threshold,**{k:mean([r[k] for r in ss]) for k in ('precision_at_k','mrr_at_k','success_at_10','pooled_recall_at_k')}})
    domain=[]
    for form in FORMS:
        for mode in ('exact','ann'):
            for name,_,_ in SYSTEMS:
                for d in sorted({t['domain'] for t in topics}):
                    rr=[r for r in groups[form,mode,name] if r['domain']==d];assert len(rr)==4
                    domain.append({'form':form,'mode':mode,'system':name,'domain':d,'topics':4,**{k:mean([r[k] for r in rr]) for k in METRICS}})
    # Typo rankings are graded against the SAME final topic qrels, not a new ideal.
    diagnostic_rows=[]
    for did,tid in [('D03','T06'),('D04','T10')]:
        for name,model,method in SYSTEMS:
            d=load(runpath(did,model,'ann'));ranking=[x['doc_id'] for x in d['rankings'][method]]
            ref=reference_metrics(ranking,{pid:v['grade'] for pid,v in all_j[tid].items()})
            normal=next(r for r in groups['natural','ann',name] if r['topic_id']==tid)
            diagnostic_rows.append({'diagnostic':did,'topic_id':tid,'system':name,**ref,'ndcg_change_vs_correct_spelling':ref['ndcg_at_k']-normal['ndcg_at_k'],'p10_change_vs_correct_spelling':ref['precision_at_k']-normal['precision_at_k']})
    validation=run_validation();validation['actual_configurations_cross_checked']=len(rows)
    qrel_hash=hashlib.sha256(json.dumps(evidence,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    result={'status':'complete_provisional_assistant_evaluation','completed_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'qrels_sha256':qrel_hash,'judgments':sum(len(j) for j in all_j.values()),'topics':24,'text_queries':48,'canonical_documents':3215242,
       'assessment_coverage':coverage,'grade_distribution':grade_counts,'aggregate':aggregate,'paired_comparisons':paired,'threshold_sensitivity':thresholds,'domain_metrics':domain,'typo_metrics':diagnostic_rows,'tail_sample':tail_rows,'independent_metric_validation':validation,
       'limitations':['Assistant-authored research needs and assistant judgments; no independent human gold or agreement estimate.','Same incomplete corpus-wide relevance pool for every system; pooled recall is not corpus recall.','Twenty-four topics, not 48 independent research needs.','Exact search relative to stored float16 vectors.','Model/context/training budgets differ.'],'source_hashes_unchanged':True}
    json_write(OUT/'completed_metrics.json',result);json_write(OUT/'judgment_evidence.json',evidence)
    for name,rr in [('aggregate_metrics',aggregate),('paired_comparisons',paired),('threshold_sensitivity',thresholds),('domain_metrics',domain),('typo_metrics',diagnostic_rows),('final_assessment_coverage',coverage),('tail_sample_assessments',tail_rows)]:csv_write(OUT/(name+'.csv'),rr)

    # Retain the partial delivery as an immutable historical snapshot.
    history=OUT/'initial_partial';history.mkdir(exist_ok=True)
    for name in ('evaluation_report.md','verification.json','assessment_status.json','engineering_and_p1_metrics.json','assessment_coverage.csv'):
        if (OUT/name).exists() and not (history/name).exists():shutil.copy2(OUT/name,history/name)
    json_write(OUT/'assessment_status.json',{'status':result['status'],'core_pairs':counts['core_top20_pairs'],'tail_pairs':counts['tail_pairs'],'typo_additions':counts['diagnostic_additions'],'assessed_pairs':result['judgments'],'pending_pairs':0,'qrels_sha256':qrel_hash,'human_gold':False,'assessment_agents':{'T01-T08':'assess_ml_nlp','T09-T15':'assess_vision_physics','T16':'coordinator','T17-T22':'assess_math_systems','T23':'assess_math_systems + coordinator','T24':'coordinator','tail_samples_and_typo_supplement':'coordinator'},'prior_labels':'120 earlier full-abstract labels retained; no changes to their grades'})
    engineer=load(OUT/'engineering_and_p1_metrics.json');same=load(OUT/'same_vector_audit.json');adapter=load(OUT/'specter_adapter_audit.json')
    assert len(same['rows'])==96 and all(r['repeat_bitwise_equal'] and r['matches_original_exact'] and r['matches_original_ann'] for r in same['rows'])
    def metric_table(form,mode):
        return table(['System']+HEADERS,[[a['system']]+[fmt(a[k]) for k in METRICS] for a in aggregate if a['form']==form and a['mode']==mode])
    lines=['# Completed evaluation: BM25S, Qwen3 and SPECTER2','',
      '**Status: all planned primary metrics calculated; provisional assistant relevance judgments, not independent human ground truth.**','',
      f'Corpus: **3,215,242 papers**. Research needs: **24**, each with a natural-language query and a technical wording (**48 strings**). Final shared judgments: **{result["judgments"]:,} topic–paper pairs**, comprising {counts["core_top20_pairs"]:,} main-pool pairs, {counts["tail_pairs"]} fixed tail samples and {counts["diagnostic_additions"]} additional typo-diagnostic pairs. **Zero unjudged papers in any scored top ten.** Exact-title lookup is excluded. Retrieval source and configuration were unchanged.','',
      'BM25, dense and equal-weight RRF were evaluated with both encoders. BM25 rankings are identical across model settings, leaving five unique systems. Natural wording is primary; technical wording is a separate paired diagnostic. The earlier P@1-only report is preserved under `initial_partial/`.','',
      '## Primary results: natural-language questions, exact vector search','',metric_table('natural','exact'),'',
      'Useful means grade ≥2. Grade0 unrelated; grade1 related but misses an essential facet; grade2 useful/partial; grade3 directly addresses the need. nDCG uses gains 0/1/3/7 and log2 discount. It is not a percentage of useful papers. Pooled recall has the common judged-pool denominator, not all relevant arXiv papers.','',
      '## Deployed results: natural-language questions, ANN search','',metric_table('natural','ann'),'',
      'Exact search removes HNSW approximation from the relevance comparison but remains exact only relative to the stored float16 vectors. For RRF, exact/ANN describes its dense branch.','',
      '## Paired comparisons over 24 research topics','',
      '10,000 topic-bootstrap resamples, fixed seed20261025. Positive difference favors the left system. Intervals reflect variation across this authored topic set; they do not capture judgment errors or establish real-user population performance. No formal significance claim or multiple-comparison-adjusted hypothesis test is made.','']
    for metric,title in [('ndcg_at_k','nDCG@10'),('precision_at_k','P@10')]:
        lines.extend([f'### Natural / exact: {title}', '',table(['Left − right','Mean difference','95% bootstrap interval','Wins / ties / losses'],[[r['left']+' − '+r['right'],f'{r["difference"]:+.3f}',f'[{r["ci_low"]:+.3f}, {r["ci_high"]:+.3f}]',f'{r["wins"]} / {r["ties"]} / {r["losses"]}'] for r in paired if r['form']=='natural' and r['mode']=='exact' and r['metric']==metric]),''])
    leaders=sorted([a for a in aggregate if a['form']=='natural' and a['mode']=='exact'],key=lambda a:a['ndcg_at_k'],reverse=True)
    lines.extend([f'On these provisional natural-language judgments, **{leaders[0]["system"]}** has the highest mean exact nDCG@10 ({leaders[0]["ndcg_at_k"]:.3f}). Read the paired intervals and P@10 alongside that ordering; this small authored suite does not establish a universal winner. All paired metrics/modes are in `paired_comparisons.csv`.','',
      '## Technical-wording diagnostic','', 'These are original paired test strings, not generated rewrites inserted into the natural-language retrieval path. Each pair has the same research intent and shares its topic qrels. The two wordings are not treated as 48 independent needs.','',
      '### Exact','',metric_table('technical','exact'),'','### ANN','',metric_table('technical','ann'),''])
    wording=[]
    for name,_,_ in SYSTEMS:
        a=groups['technical','exact',name];b=groups['natural','exact',name]
        delta=np.array([aa['ndcg_at_k']-bb['ndcg_at_k'] for aa,bb in zip(a,b)]);ci=np.quantile(delta[indices].mean(axis=1),[.025,.975])
        wording.append([name,f'{delta.mean():+.3f}',f'[{ci[0]:+.3f}, {ci[1]:+.3f}]'])
    lines.extend([table(['System','Technical − natural nDCG@10','95% paired topic interval'],wording),'','## Domain breakdown','', 'Four topics per domain. These averages are descriptive; each topic has equal weight.',''])
    for metric,label in [('ndcg_at_k','nDCG@10'),('precision_at_k','P@10')]:
        lines.extend([f'### Natural / exact: {label}','',table(['Domain']+[a[0] for a in SYSTEMS],[[d]+[fmt(next(r[metric] for r in domain if r['form']=='natural' and r['mode']=='exact' and r['system']==name and r['domain']==d)) for name,_,_ in SYSTEMS] for d in sorted({t['domain'] for t in topics})]),''])
    lines.extend(['## Relevance-threshold sensitivity','', 'Natural / exact P@10 at three useful-paper thresholds. Graded nDCG retains its original gains and is not rebinarized here. MRR, Success and pooled-recall sensitivity for all configurations are in `threshold_sensitivity.csv`.','',
      table(['System','Grade ≥1','Grade ≥2','Grade =3'],[[name]+[fmt(next(r['precision_at_k'] for r in thresholds if r['form']=='natural' and r['mode']=='exact' and r['system']==name and r['threshold']==th)) for th in (1,2,3)] for name,_,_ in SYSTEMS]),'',
      '## Failure and judgment-coverage checks','',table(['System','Natural exact queries with no useful top10','Undefined nDCG topics','Judged top10 coverage'],[[name,sum(r['success_at_10']==0 for r in groups['natural','exact',name]),sum(r['ndcg_at_k'] is None for r in groups['natural','exact',name]),'100%'] for name,_,_ in SYSTEMS]),'',
      'No missing grade is silently converted to irrelevant. A discovery query with no useful retrieved paper has Success=0 and MRR=0. If a whole shared pool has zero graded gain, nDCG is undefined and its count is reported; inspected corpus-presence examples were assessed normally, not forced positive.','',
      '## Approximate-search accuracy','',
      table(['Wording','Encoder','Mean overlap@10','Minimum @10','Mean overlap@100'],[[form,m]+[fmt(v) for v in (statistics.mean(r['overlap'] for r in engineer['ann_exact_agreement'] if r['form']==form and r['model']==m and r['k']==10),min(r['overlap'] for r in engineer['ann_exact_agreement'] if r['form']==form and r['model']==m and r['k']==10),statistics.mean(r['overlap'] for r in engineer['ann_exact_agreement'] if r['form']==form and r['model']==m and r['k']==100))] for form in FORMS for m in MODELS]),'',
      'Neighbor overlap is index accuracy, not semantic relevance. The separate same-vector audit passed96/96 checks: identical vectors were submitted to both search modes; repeated CPU encodings were bitwise equal; exact and ANN top100 rankings matched the original API runs. Current ef=128 was retained without tuning. Qwen retained every exact top10 neighbor on this query suite; SPECTER natural mean overlap0.971 is slightly below the plan’s0.98 engineering target.','',
      f'SPECTER query adapter activation was verified: `{adapter["active_adapters"]}`, {len(adapter["query_adapter_forward_calls"])} adapter-module forward calls, and an active-versus-disabled vector cosine of {adapter["cosine_active_vs_disabled"]:.4f}. This comparison used a separate evaluation-only encoder instance.','',
      '## Local CPU latency','', 'i5-1335U,16GB RAM, no GPU; four PyTorch threads. One warm-up pass discarded, then five repeats ×24 natural queries =120 measured samples per encoder, concurrency one, randomized query order and alternating model blocks. Existing locally cached models were used offline. These measurements precede annotation work; the laptop had swap in use.','',
      table(['Encoder','Component','p50 ms','p95 ms'],[[r['model'],r['component'],f'{r["p50_ms"]:.1f}',f'{r["p95_ms"]:.1f}'] for r in engineer['latency'] if r['component']!='encoder_load_ms']),'',
      'The comparison API executes all branches sequentially. Dense total = query encoding + vector retrieval; hybrid pipeline = BM25 + dense total + fusion. Branch totals exclude encoder loading and metadata; comparison total includes preparation and metadata but excludes HTTP transport/serialization and post-timer status bookkeeping. BM25 timings are from mixed-workload calls, not isolated throughput tests. Do not interpret these laptop/cache observations as model-independent speed guarantees. All240 measured repeats retained the original top10 per branch.','',
      '## Pool-depth and typo diagnostics','',f'Of48 fixed samples outside the existing top20 pools, {sum(r["useful"] for r in tail_rows)} were useful (grade≥2). Selection was uniform from the deduplicated union of ranks21–100 across every saved method, wording and search mode, two per topic, seed `20261025:tail:<topic_id>`. This is a limited depth check, not a corpus-recall estimate. All48 labels enter the final common qrels; grade counts and reasons are in `tail_sample_assessments.csv`.','',
      f'Typo queries keep the same T06/T10 intent and final ideal ranking as their correctly spelled counterparts. Nine typo-result papers outside the original main pool were assessed; one already occurs in the tail sample, leaving {counts["diagnostic_additions"]} additional unique T10 pairs. Every system was rescored together. These are two robustness cases, not two additional independent topics.','',
      table(['Diagnostic','System','P@10','nDCG@10','Δ P@10','Δ nDCG@10'],[[r['diagnostic'],r['system'],fmt(r['precision_at_k']),fmt(r['ndcg_at_k']),f'{r["p10_change_vs_correct_spelling"]:+.3f}',f'{r["ndcg_change_vs_correct_spelling"]:+.3f}'] for r in diagnostic_rows]),'',
      'The broad queries “attention” and “quantum computing” have no hidden intended topic, so precision is not fabricated for them. The live restaurant request and train-booking action are outside paper retrieval; returning neighbors does not answer them. The current engine has no validated abstention mechanism. Full diagnostic rankings and abstracts are retained in `runs/Dxx-*.json` and `diagnostics.json`.','',
      '## Per-query results and full abstracts','', 'Each linked booklet contains the full stored abstracts in fixed shuffled order, top20 rank tables for both wordings and exact/ANN configurations, and the final grade/reason for every pooled paper. These are abstract-based assessments, not full-paper reviews.',''])
    for t in topics:
        tid=t['id'];lines.extend([f'### {tid} — {t["research_need"]}','',f'Natural: {t["natural_query"]}','',f'Technical: {t["technical_query"]}','',f'[All papers, full abstracts, ranks and judgments](queries/eval_{tid}.md)','',
          table(['Natural / exact system']+HEADERS,[[name]+[fmt(next(r for r in groups['natural','exact',name] if r['topic_id']==tid)[k]) for k in METRICS] for name,_,_ in SYSTEMS]),''])
        p=OUT/'queries'/f'eval_{tid}.md';original=p.read_text().split('\n## Final shared judgments')[0]
        original=original.replace('Missing grades are pending, never negative.','All papers in this pool now have provisional full-abstract judgments.')
        extra_ids=set(paper_maps[tid])-{a['doc_id'] for a in load(OUT/'pools'/f'{tid}.json')['papers']}
        appendix=['','## Final shared judgments','',table(['arXiv ID','Grade','Reason'],[[link(pid),v['grade'],v['reason']] for pid,v in all_j[tid].items()]),'', '## Additional assessed tail/typo candidates','']
        for pid in sorted(extra_ids):
            paper=paper_maps[tid][pid];appendix.extend([f'### arXiv:{pid} | {paper["title"]}','',f'Abstract: {paper["abstract"]}',''])
        p.write_text(original+'\n'.join(appendix))
    lines.extend(['## How the scores were calculated','',
      'P@k = useful results among the first k ÷k. nDCG@10 = discounted graded gain of returned top10 ÷ideal discounted gain of the ten highest grades in the common topic pool. MRR@10 = reciprocal rank of the first useful result, or0. Success@10 =1 when at least one useful paper is found, otherwise0. Pooled recall@10 = useful retrieved top10 ÷all useful papers in that topic’s final judged pool. Query-level values are macro-averaged over24 topics.','',
      'The existing production metric helper was cross-checked against independently implemented arithmetic for all576 saved query/model/mode/method configurations, plus100 randomized cases at two cutoffs and three thresholds, hand-worked gains, short-result denominators and zero-positive policies. Full scoring refuses incomplete pools.','',
      '## Reproducibility and interpretation limits','',
      '- All192 primary API calls used the existing production path, full canonical corpus,100 candidates per branch, equal RRF weights,k=60,ef=128; no recency bonus or reranker exists in this backend. No re-embedding, production-source edit or ranking tuning occurred.',
      '- BM25 top100 IDs and scores match across model/exactness settings for all48 strings. Its3,215,335 source rows are masked to3,215,242 canonical final occurrences; both vector collections have3,215,242 points. Existing ingestion audits, current health/counts and returned metadata were checked; an exhaustive new vector/source scan was not repeated.',
      '- Qwen0.6B uses its pinned checkpoint, document-compatible instruction, last-token pooling and1024-token limit. SPECTER uses the ad-hoc query adapter, CLS and512-token limit. BM25 keeps doubled-title weighting and full-corpus statistics. These are deployed configurations with different training and context budgets.',
      '- Judgments are assistant assessments across six fields, not independent human gold. Three agents and the coordinator read distinct topic pools without model/rank columns; the coordinator also assessed the tail/typo samples and checked schema/arithmetic. Earlier120 abstract judgments were retained. Twelve fixed coordinator full-abstract spot checks agreed with the saved grades (see `coordinator_audit.json`); this small same-assistant review is not human validation or an inter-rater reliability study. The team had access to project history, so this is not an independent double-blind study.',
      '- Query authorship and relevance assessment both involve the assistant. Natural/technical pairs were not independently human-validated. Some stored abstracts are incomplete, and partial-usefulness boundaries are subjective; graded reasons and threshold sensitivity expose those choices for review.',
      '- The test set is balanced by authored research need, not sampled user traffic. Twenty-four topics cannot establish an arXiv-wide success rate. Pooled recall and nDCG ideals remain conditional on the shared incomplete corpus-wide judgment collection. No exhaustive recall or MAP is claimed.',
      '- Optional external-benchmark and paper-to-paper similarity tracks are separate future experiments; no scores for them are implied. Previous reports with different corpora, queries or relevance pools are not directly comparable.', '',
      '## Files and rerun commands','',
      f'Final qrel evidence SHA256: `{qrel_hash}`. `metrics.json`/`metrics.csv` retain per-configuration scores; `completed_metrics.json` contains summaries, intervals, domain/threshold/typo breakdowns; `judgments.json` and `judgment_evidence.json` retain grades, reasons and abstract hashes. `final_assessment_coverage.csv` lists zero pending labels. The frozen queries, manifest, environment, raw runs, vector checks and original partial delivery are preserved.','',
      '```bash\n.venv/bin/python scripts/evaluate_full_benchmark.py score\n.venv/bin/python scripts/complete_full_benchmark_report.py\n```',''])
    (OUT/'evaluation_report.md').write_text('\n'.join(lines))
    json_write(OUT/'verification.json',{'status':result['status'],'source_hashes_unchanged':True,'query_hash_unchanged':True,'main_api_calls':192,'core_pairs':counts['core_top20_pairs'],'tail_pairs':counts['tail_pairs'],'typo_pairs':counts['diagnostic_additions'],'all_judged_pairs':result['judgments'],'pending':0,'scored_configurations':576,'unique_scored_configurations':480,'top10_judgment_coverage':1,'same_vector_checks':96,'independent_metric_validation':validation,'qrels_sha256':qrel_hash,'analysis_script_sha256':{str(p.relative_to(ROOT)):digest(p) for p in [ROOT/'scripts/evaluate_full_benchmark.py',ROOT/'scripts/benchmark_assessment.py',Path(__file__)]}})
    print(OUT/'evaluation_report.md');print(json.dumps([a for a in aggregate if a['form']=='natural' and a['mode']=='exact'],indent=2))

if __name__=='__main__':main()
