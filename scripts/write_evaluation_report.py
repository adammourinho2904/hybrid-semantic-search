"""Render the recorded diagnostic results into a Markdown report."""
import json,csv,datetime
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/autonomous_evaluation'
def load(n):return json.loads((OUT/n).read_text())
def f(x):return 'undefined' if x is None else f'{x:.3f}'
def pct(x):return f'{100*x:.1f}%'
def mdtable(headers,rows):
 clean=lambda v:str(v).replace('|','\\|').replace('\n',' ')
 return '\n'.join(['| '+' | '.join(map(clean,headers))+' |','| '+' | '.join(['---']*len(headers))+' |',*['| '+' | '.join(map(clean,row))+' |' for row in rows]])
def main():
 s=load('summary.json');ann=load('ann_balanced_summary.json');env=load('environment.json');res=load('resources.json');balancedres=load('ann_balanced_resources.json');refs=load('exact_references.json');queries=json.loads((ROOT/'evaluation/benchmark_queries.json').read_text());runs=load('baseline_runs.json');judgments=load('automated_judgments.json')
 metrics=list(csv.DictReader((OUT/'topic_metrics.csv').open()));known=list(csv.DictReader((OUT/'known_paper_metrics.csv').open()))
 names={'bm25':'BM25S','dense':'SPECTER2','hybrid':'Hybrid RRF'}
 topic_table=lambda group:mdtable(['Method','Queries','P@5','nDCG@5','MRR@5','Pooled recall@5'],[[names[m],v['queries'],f(v['precision_at_k']),f(v['ndcg_at_k']),f(v['mrr_at_k']),f(v['pooled_recall_at_k'])] for m,v in s['quality'][group].items()])
 query_rows=[]
 for q in queries:
  if q['type']=='known_paper':continue
  rows={x['method']:x for x in metrics if x['query_id']==q['id'] and x['relevance_threshold']=='2'}
  query_rows.append([q['id'],q['query'],*[f(float(rows[m]['precision_at_k']))+' / '+f(float(rows[m]['ndcg_at_k'])) for m in names]])
 known_rows=[]
 for q in queries:
  if q['type']!='known_paper':continue
  rows={x['method']:x for x in known if x['query_id']==q['id']}
  known_rows.append([q['id'],q['query'],q['target_id'],*[rows[m]['rank'] or '>100' for m in names]])
 latency_rows=[[names.get(m,m),v['samples'],f"{v['median_ms']:.1f}",f"{v['p95_ms']:.1f}",f"{v['max_ms']:.1f}"] for m,v in s['latency'].items() if m in ['bm25','dense','hybrid','query_encoding','metadata','comparison_total']]
 ann_rows=[[ef,ann[ef]['samples'],pct(ann[ef]['mean_recall_at_5']),pct(ann[ef]['mean_recall_at_10']),pct(ann[ef]['mean_recall_at_100']),pct(ann[ef]['minimum_recall_at_100']),f"{ann[ef]['median_ms']:.1f}",f"{ann[ef]['p95_ms']:.1f}"] for ef in ['128','256','512']]
 benchmark_peak=max(res['benchmark_peak_rss'],balancedres['engine_peak_rss'])/1024**3
 qpeak=balancedres['qdrant_tree_peak_rss']/1024**3
 available=balancedres['minimum_system_available']/1024**3
 exactmedian=float(np.median([x['exact_ms'] for x in refs.values()]))
 # Every displayed rank has a source paper and an assessment; final index health is checked separately.
 for q in queries:
  if q['type']!='known_paper':
   for items in runs[q['id']]['rankings'].values():assert all(x['doc_id'] in judgments[q['id']] for x in items[:5])
 date=datetime.datetime.fromtimestamp(env['started_unix'],datetime.timezone(datetime.timedelta(hours=5,minutes=30))).strftime('%d %B %Y, %H:%M IST')
 report=f'''# arXiv hybrid search: autonomous evaluation report

Evaluated: **{date}**. Hardware: the user's **Intel Core i5-1335U, 16 GB RAM**, CPU inference, local SSD-backed Qdrant. This is a diagnostic evaluation of the existing prototype, not a human-validated or publication-grade benchmark.

## Main finding

**Hybrid RRF gave the best average topic-discovery results in this test, but it did not win every query and did not solve known-paper lookup.** Across the 12 vague queries, automated P@5 was **0.817 for hybrid, 0.667 for BM25S, and 0.600 for SPECTER2**. For the four known-paper queries, raw BM25S had better MRR@10 than hybrid. Exact-title and author handling remain clear product gaps.

These relevance scores use **the assistant's method-blinded assessments of titles and abstracts**, not independent human judgments. All 183 assessments and reasons are saved for review. Treat the findings as evidence for the next iteration, not established universal performance.

## What was tested

- The **20 queries agreed in the chat**: 12 vague discovery queries, four technical controls, four known-paper queries. The four lookup queries target three distinct papers.
- Corpus: **3,215,242 canonical papers**, drawn from 3,215,335 source rows; 93 duplicate occurrences are resolved using the final occurrence. BM25's canonical eligibility mask matches Qdrant. Its original BM25 scoring statistics were not rebuilt.
- BM25S: existing full index, English stemming/stopword handling, title repeated twice plus abstract; no exact-phrase, exact-title, or author-specific rule.
- Dense: SPECTER2 base plus adhoc-query adapter on CPU, cosine search against stored 768-dimensional float16 paper embeddings.
- Hybrid: equal-weight RRF, constant 60, **100 candidates per branch**. The hybrid candidate union can contain up to 200 papers.
- Default HNSW ef: **128**. Vectors and HNSW graph remain on disk. No retriever or model settings were changed during this assessment.
- Qdrant reported **green**, all 3,215,242 vectors indexed, optimizer status **ok** at the start and end of the main run.

### Judgment protocol

For each of the 16 topic queries, I graded the complete deduplicated union of each method's **top five**: **183 query-paper pairs**. The presentation was deterministically shuffled and omitted retrieval-method labels, ranks, and scores. Query intent was fixed before assessment. Grades are 0 irrelevant, 1 background, 2 useful, 3 directly relevant; binary metrics use grades 2–3. nDCG uses gains `2**grade - 1`.

Broad queries admitted multiple valid research directions. One explicit boundary matters: the forgetting query was scoped to **deliberate unlearning**, while ordinary catastrophic forgetting counted as background. That is a defensible agreed intent, but a user who meant accidental forgetting would reasonably judge it differently. The reliability query allowed factuality, hallucinations, calibration, verification, robustness, and grounding.

**Quality cutoff is five, not ten.** Top-ten rankings and top-100 branch candidates are retained, but top-ten relevance scores are not claimed because those additional papers were not all judged. Full abstracts are retained in the raw pool; assessments relied on titles and abstract excerpts, with complete abstracts inspected where needed. No full-paper or scientific-validity review was performed.

## Topic-discovery quality

### All 16 topic queries

{topic_table('all_topics')}

Hybrid retrieved **69 useful/direct papers out of 80 displayed slots**, versus 60/80 for BM25S and 55/80 for dense search. Pooled recall is only recall against known relevant papers in the judged union, not every relevant paper in arXiv.

### The 12 vague queries: primary user scenario

{topic_table('vague')}

Hybrid improved P@5 by **15.0 percentage points** over BM25S on this small set. It exceeded BM25S nDCG on **8 of 12** vague queries and lost on four. It also exceeded dense nDCG on eight and lost on four. **Dense search alone was not consistently better than keywords for vague wording**: its average nDCG was slightly higher than BM25S, but its precision was lower.

### Four technical controls

{topic_table('technical')}

Technical terminology was much easier for all three methods. These controls are not all equivalent paraphrases: the hospital query is narrower than general federated differential privacy, while transit detection is narrower than general exoplanet discovery. Do not attribute every difference between them solely to wording.

### Per-query topic results

Each method cell is **P@5 / nDCG@5**.

{mdtable(['ID','Query','BM25S','SPECTER2','Hybrid'],query_rows)}

### Robustness to judgment threshold

Average P@5 across all 16 topic queries:

{mdtable(['Grades considered relevant','BM25S','SPECTER2','Hybrid'],[[label,*[f(s['precision_grade_threshold_sensitivity'][str(t)][m]) for m in names]] for t,label in [(1,'1–3: includes background'),(2,'2–3: primary setting'),(3,'3 only: strict direct relevance')]])}

Hybrid remains the highest-average method under all three thresholds. This does not replace inter-assessor agreement; the same assessor supplied all grades.

Exploratory paired bootstrap resampling of the 16 queries gave a hybrid-minus-BM25S nDCG difference of **+0.149**, with a conditional 95% resampling interval of **+0.063 to +0.237**. Against dense, the difference was **+0.104**, interval **+0.033 to +0.171**. These ranges are conditional on this deliberately selected query set and these automated labels. They do not establish population-level significance or account for annotation bias. Hybrid beat BM25S on 11 queries, tied one, and lost four.

## Concrete successes and failures

1. **Hospital collaboration is a clear hybrid success.** BM25S returned secure record storage and patient-video detection alongside relevant work. Dense found private model-transfer methods. Hybrid's top five were all useful/direct, including *UniTrans* (`2501.11388`) and *DeCaPH* (`2402.00205`): P@5 **1.0**, versus **0.4** BM25S and **0.8** dense.
2. **“Finding things that don't look normal” exposes lexical noise.** BM25S and hybrid ranked *Rumsfeld Hadrons* (`0706.2709`) first. Dense ranked *Robust, Deep and Inductive Anomaly Detection* (`1704.06743`) and *Abnormal Object Recognition* (`1411.2214`) first and second. Dense nDCG was **0.816**, hybrid **0.638**, BM25S **0.232**. Hybrid's larger relevant count did not mean the best ordering.
3. **Unlearning remains an intent problem.** For the vague forgetting query, BM25S's top five contained no grade-2/3 result; dense had two, hybrid one. Most results discussed preventing or explaining accidental forgetting. The technical control *machine unlearning*, under the same intent, had P@5 **1.0** for all methods. A reranker cannot always substitute for clearer intent or query expansion.
4. **External-information QA is a hybrid regression.** BM25S P@5 was **1.0**, dense **0.4**, hybrid **0.8**. Dense included closed-book/self-knowledge work that did not actually retrieve external information. Broad wording does not guarantee dense superiority.
5. **Galaxy search shows complementary coverage and drift.** Dense drifted into morphology-classification tools. Hybrid surfaced direct formation/assembly papers and achieved P@5 **1.0**, versus **0.8** BM25S and **0.4** dense.

The rankings and assessments are auditable in [baseline runs](autonomous_evaluation/baseline_runs.json), [blinded pool](autonomous_evaluation/blind_pool.json), and [automated grades with reasons](autonomous_evaluation/automated_judgments.json).

## Known-paper lookup

Ranks in the captured baseline candidate lists:

{mdtable(['ID','Query','Expected arXiv ID','BM25S rank','Dense rank','Hybrid rank'],known_rows)}

`>100` means absent from the dense top 100, not absent from the corpus. All expected IDs exist in the metadata store. Hybrid ranks are in its merged candidate list.

{mdtable(['Method','Success@1','Success@5','Success@10','Success@100','MRR@10'],[[names[m],*[pct(s['known_paper'][m][k]) for k in ['success_at_1','success_at_5','success_at_10','success_at_100']],f(s['known_paper'][m]['rr_at_10'])] for m in names])}

The original Attention paper is at BM25 rank **39**, and adding “Vaswani” does not change that rank. Authors are not in the current BM25 index. Hybrid pushes it to **77** because it lacks support from the dense list. BERT falls from BM25 rank **1** to hybrid rank **7**. Conversely, hybrid improves ResNet from rank **2** to **1**.

**Exact dense search also did not retrieve Attention or BERT within its top 100 for these queries**; ResNet was rank two. Thus the observed lookup failures are not just approximate-index misses. With only four formulations/three targets, these percentages are diagnostic, not broad lookup-performance estimates. No author-only filter evaluation was performed because that feature is not implemented.

## HNSW accuracy versus exact vector search

This measures **nearest-neighbor agreement**, not research relevance. References are exact top-100 searches over all stored float16 vectors using the same query vectors. Equal-score ties may affect exact set membership at a cutoff.

After the initial ordered sweep showed cache-sensitive timings, I ran a follow-up with **three seeded, shuffled passes across all 20 queries and ef values**: 180 ANN searches, 60 per ef. No parameters were tuned against the relevance labels.

{mdtable(['Search ef','Samples','Mean R@5','Mean R@10','Mean R@100','Worst R@100','Median search ms','Descriptive p95 ms'],ann_rows)}

Exact-reference median search time in the follow-up was **{exactmedian:.1f} ms** across 20 queries. The ANN table excludes model encoding and metadata work. It is a warmer, separate microbenchmark and must not be treated as end-to-end user latency.

The worst ef=128 case was the abnormality query, with **66% Recall@100**. ef=256 improved that query to **81%**, and ef=512 to **91%**. Overall, ef=256 recovered all exact top-five and top-ten neighbors in this test; ef=512 provided more complete candidate coverage at higher cost. Average recall can hide query-specific failures.

**Implication:** ef=128 is defensible as a speed setting; ef=256 is a candidate for a quality-focused mode; ef=512 is useful for deeper recall checks. These are trade-offs to validate on held-out queries, not settings silently applied to your app. The relevance tables describe the existing ef=128 service, and exact-search relevance was not independently graded.

## Latency on your CPU

Three passes over the 20 queries, with later passes shuffled: **60 samples per method**. The model was initialized and warmed before measurement. Each search re-encoded its query. BM25, dense retrieval and fusion were executed sequentially; hybrid time sums the shared branch timings. This is not a three-service concurrent load test.

{mdtable(['Component','Samples','Median ms','Descriptive p95 ms','Maximum ms'],latency_rows)}

A typical measured hybrid retrieval pipeline was about **0.55 seconds**, excluding metadata hydration. Query encoding's median was about **31 ms**, while the whole semantic branch's median was **529 ms**. For these short queries on this run, vector search/storage behavior mattered more than model encoding.

The p95 values are descriptive estimates from 60 repeated, dependent observations over 20 queries. They are not a stable production tail-latency guarantee. Cached pages, background work, and notebook/UI residency affect timings; baseline and warmer ANN follow-up timings should not be mixed.

## Resources and data integrity

- Peak isolated benchmark-engine RSS across the measurements: **{benchmark_peak:.2f} GiB**.
- Peak Qdrant process-tree RSS in the corrected ANN follow-up: **{qpeak:.2f} GiB**.
- Minimum system available memory in that follow-up: **{available:.2f} GiB**.
- These RSS measurements include resident memory-mapped pages and can overlap/shared-cache accounting; summing them does not give unique physical memory use. The UI was also resident. They are sampled peaks over these tests, not a full-load capacity guarantee.
- The first resource sampler accidentally observed Docker's small bash wrapper instead of its Qdrant child. Those numbers are marked invalid and preserved separately; the Qdrant figure above uses corrected recursive process-tree sampling.
- The earlier full artifact audit passed every chunk, source/BM25 ID alignment, dimension, finite-value and norm checks: norms approximately **0.99981–1.00019** after float16 saving. No embeddings were regenerated or altered by this evaluation.
- Artifact integrity cannot retrospectively prove the precise document-model revision: copied worker manifests were unavailable. The document-generation configuration was supplied by the user; query-model provenance is saved with the runs.

## Recommended next steps

1. **Add a separate known-paper lookup route using normalized exact titles and author metadata.** Preserve raw BM25 as the evaluation baseline. This directly addresses the Attention/BERT evidence and needs no embedding regeneration.
2. **Improve vague-query intent handling before assuming the encoder is sufficient.** Begin with a controlled unlearning paraphrase set and query expansion/disambiguation. Keep the original query and compare expanded retrieval against a held-out set.
3. **Test ef=256 as a quality-focused option.** It improved neighbor recovery at measurable cost. Keep ef=128 as the recorded baseline until the relevance/latency trade-off is checked on more queries.
4. **Evaluate a cross-encoder reranker on the hybrid candidates.** The abnormality query supplies a useful failure: good papers are available but an irrelevant paper ranks first. Measure P@5/nDCG@5 gain alongside added CPU time. No reranker was installed or tested here.
5. **Validate the labels and expand the benchmark.** Have a human review a sample, especially grades 1/2 and broad-query intents. Add more math/physics/biology queries and a larger known-paper set, then reserve a held-out portion before tuning weights or choosing models.

The current evidence supports keeping hybrid as the prototype's default topic-search baseline. It does **not** support claiming that hybrid always wins, that SPECTER2 alone solves vague discovery, or that known-paper lookup is already reliable.

## Scope and limitations

- This is a small, deliberately chosen diagnostic set agreed after earlier informal project testing, not a pristine held-out sample of actual user traffic.
- One automated assessor graded title/abstract evidence; the assessor also built the prototype and knows its architecture. Shuffling method labels reduces some bias but does not create independent human ground truth.
- Only top-five topic quality was exhaustively graded. There is no gold corpus-level relevance recall, no full-text assessment and no quantitative subtopic-diversity evaluation.
- The hybrid candidate pooled recall of 1.0 in the raw metrics is **structural**: its union contains all documents in the contributors' top-five judgment pool. It is not evidence of perfect retrieval. Candidate recall remains a diagnostic only until a deeper, independently constructed pool is judged.
- All benchmarks are on this local machine and snapshot. No alternative embedding model, author-only search, exact-title enhancement, or cross-encoder was compared.
- No automated grades were written into your interface's manual-judgment database. Your retrieval configuration and original indexes were not changed.

## Reproducibility and files

- [Fixed queries and intent definitions](../evaluation/benchmark_queries.json)
- [Assessment protocol](autonomous_evaluation/assessment_protocol.md)
- [Machine-readable summary](autonomous_evaluation/summary.json)
- [Per-query topic metrics, including threshold sensitivity](autonomous_evaluation/topic_metrics.csv)
- [Known-paper ranks and scores](autonomous_evaluation/known_paper_metrics.csv)
- [All 60 pipeline timing samples](autonomous_evaluation/latency_samples.csv)
- [Balanced ANN summary](autonomous_evaluation/ann_balanced_summary.json) and [180 samples](autonomous_evaluation/ann_balanced_samples.json)
- [Exact neighbor references](autonomous_evaluation/exact_references.json) and [fixed query vectors](autonomous_evaluation/query_vectors.json)
- [Corrected process-tree resource measurements](autonomous_evaluation/ann_balanced_resources.json)
- [Execution environment](autonomous_evaluation/environment.json)

Commands from the project root:

```bash
# Recompute metric tables from the saved rankings and automated grades:
.venv/bin/python scripts/summarize_autonomous_evaluation.py
.venv/bin/python scripts/write_evaluation_report.py

# Rerun retrieval/timing and ANN measurements (overwrites the diagnostic result files):
.venv/bin/python scripts/run_autonomous_evaluation.py
.venv/bin/python scripts/evaluate_ann_balanced.py
```

If rerunning changes the judged pool, re-assess newly retrieved documents before recomputing quality. The summarizer checks pool coverage and refuses incomplete/stale labels. The scripts do not modify interface judgments or retriever configuration.
'''
 (ROOT/'reports/evaluation_report.md').write_text(report)
 print('Wrote reports/evaluation_report.md:',len(report.split()),'words')
if __name__=='__main__':main()
