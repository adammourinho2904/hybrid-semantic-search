"""Render the saved query-reformulation pilot in the project's evaluation-report style."""
import argparse
import datetime as dt
import json
import statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
ORDER=['bm25','dense','hybrid','rewrite_bm25','rewrite_dense','rewrite_hybrid','rerank']
NAMES={'bm25':'Original BM25S','dense':'Original SPECTER2','hybrid':'Original hybrid RRF','rewrite_bm25':'Reformulated BM25S (control)','rewrite_dense':'Reformulated SPECTER2','rewrite_hybrid':'Original BM25S + reformulated dense','rerank':'Reformulated hybrid + TinyBERT'}

def table(headers,rows):
    clean=lambda v:str(v).replace('|','\\|').replace('\n',' ')
    return '\n'.join(['| '+' | '.join(map(clean,headers))+' |','| '+' | '.join('---' for _ in headers)+' |',*['| '+' | '.join(map(clean,r))+' |' for r in rows]])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=ROOT/'reports/query_rewrite_pilot');a=p.parse_args();b=a.output
    load=lambda n:json.loads((b/n).read_text())
    m=load('metrics.json');d=load('queries.frozen.json');manifest=load('manifest.json');reranker=load('reranker.json');agg=m['aggregate']
    date=dt.datetime.fromisoformat(manifest['completed_at']).astimezone(dt.timezone(dt.timedelta(hours=5,minutes=30))).strftime('%d %B %Y, %H:%M IST')
    quality=[[NAMES[mode],f'{agg[mode]["precision_at_k"]:.3f}',f'{agg[mode]["ndcg_at_k"]:.3f}',f'{agg[mode]["mrr_at_k"]:.3f}',round(agg[mode]['precision_at_k']*40)] for mode in ORDER]
    coverage=[[NAMES[mode],f'{100*agg[mode]["mean_known_positive_recall_at_100"]:.1f}%',str(agg[mode]['queries_with_known_positive_at_100'])+'/8',str(agg[mode]['queries_with_known_positive_at_10'])+'/8',f'{agg[mode]["known_positive_mrr_at_10"]:.3f}'] for mode in ORDER]
    paired=[]
    for r in m['paired']:
        if r['metric']!='ndcg_at_k':continue
        lo,hi=r['conditional_ci95'];paired.append([r['comparison'],f'{r["mean_delta"]:+.3f}',f'[{lo:+.3f}, {hi:+.3f}]',f'{r["wins"]}/{r["ties"]}/{r["losses"]}'])
    per=[]
    for t in d['topics']:
        rs={r['mode']:r for r in m['per_query'] if r['query_id']==t['id']}
        per.append([t['id'],t['name'],*[f'{rs[mode]["precision_at_k"]:.2f} / {rs[mode]["ndcg_at_k"]:.3f}' for mode in ['dense','rewrite_dense','rewrite_hybrid','rerank']]])
    threshold=[[str(t),*[f'{agg[mode]["precision_threshold_sensitivity"][str(t)]:.3f}' for mode in ORDER]] for t in [1,2,3]]
    qtable=table(['ID','Researcher question','Fixed scientific reformulation'],[[t['id'],t['original_query'],t['reformulated_query']] for t in d['topics']])
    seeds=table(['ID','Preselected known-positive papers'],[[t['id'],', '.join('['+p['title']+']('+p['source']+')' for p in t['anchors'])] for t in d['topics']])
    timings=reranker['samples'];median=statistics.median(r['rerank_ms'] for r in timings)
    report=f'''# arXiv hybrid search: query reformulation and reranking pilot

Evaluated: **{date}**. Hardware: **Intel Core i5-1335U, 16 GB RAM, CPU inference**. Existing BM25S, SPECTER2 embeddings and Qdrant were reused. The live API behavior was not changed.

## Main finding

**The existing embeddings retrieved much better results when the questions were reformulated into scientific vocabulary. This pilot supports improving query handling before regenerating the corpus.** Under the automated labels, SPECTER2 P@5 rose from **0.275 to 0.900**, and nDCG@5 from **0.336 to 0.846**, over the same eight questions.

The lexical control matters: reformulated BM25S also reached **P@5 0.925** and **nDCG@5 0.843**. The gain is therefore largely a benefit of clearer query terminology, not proof that dense retrieval is generally superior. The dense-versus-BM25 difference after reformulation is small and uncertain. SPECTER2 did recover more of the preselected relevant papers deeper in the top 100.

**The tested TinyBERT reranker made the rewritten hybrid worse:** P@5 fell from **0.775 to 0.575**. It was not enabled in the app. Its CPU cost was about **{median/1000:.2f} seconds per 100 candidates**, excluding model loading.

These are **provisional automated judgments on eight author-designed questions with fixed hand-authored rewrites**. They are not independent human validation and do not measure the accuracy, cost or latency of a production automatic rewriter.

## What was tested

- Eight fixed needs: single-image denoising, gradient leakage, coverage under covariate shift, GNN bottlenecks, positive/unlabeled learning, source-free adaptation, few-shot classification and space-detector laser-noise cancellation.
- Each original question retains scientific context but avoids requiring the user to know the method name. Its reformulation preserves the explicit research need in concise scientific vocabulary. Both were fixed before this pilot's retrieval calls.
- **16 existing API calls**, one per original/reformulated question. All used the same defaults: 100 candidates per retrieval branch, top ten returned for display, HNSW ef 128, RRF k=60 and equal weights. Saved rankings retain the full candidate lists.
- Corpus: **3,215,242 canonical papers**, with the existing float16 SPECTER2 vectors. No embeddings were regenerated or re-ingested.
- Baselines: original BM25S, original SPECTER2 and original hybrid RRF. Experimental hybrid: **original-query BM25S + reformulated-query dense**, using the existing `evaluation.metrics.fuse` function. Its sparse branch was not replaced.
- The later **reformulated BM25S control** uses the already saved reformulated API response. It was added after the first pilot metrics to distinguish vocabulary effects from encoder-specific effects. No queries or existing grades were retuned for that control.
- Offline reranker: [`cross-encoder/ms-marco-TinyBERT-L2-v2`](https://huggingface.co/cross-encoder/ms-marco-TinyBERT-L2-v2), via Transformers directly. It scores the **original question** against each candidate title/abstract, using CPU, four threads, batches of 16 and a 512-token cap. No sentence-transformers dependency or MiniLM embedding setup was added.
- The model card describes MS MARCO passage-ranking training; it is not a scientific-abstract specialist. Results from this small model do not establish how all cross-encoders would perform.

### Known-answer and relevance checks

Before collection, **18 known-positive papers** were selected from their primary-paper abstracts and checked in the local corpus. The selection contains two or three papers per need. It confirms that answers exist; it is not exhaustive arXiv ground truth and was not supplied to retrieval or the reranker.

The top-five quality pool combines all methods' top five plus the known positives. The initial pool had 179 pairs; the posthoc lexical control added 24, giving **203 topic–paper assessments**. All were read using their complete canonical abstracts and assigned a reason. Presentation omitted ranks and method names; the assessor nevertheless authored the questions/rewrites and knew the system, so the assessment is not independent.

Grades: **0 unrelated; 1 background or missing a required facet; 2 useful with a minor limitation; 3 direct**. P@5 and MRR@5 count grades 2–3. nDCG@5 uses gains `2**grade - 1` and a shared pool per question. No general P@10, corpus Recall@100 or full candidate relevance is claimed because those deeper results were not fully graded.

The criteria follow each actual question. For example, the adaptation question does not require entropy minimization or parameter changes specifically; output adaptation can qualify if it uses only existing weights and unlabeled test data. This avoids adding hidden restrictions after retrieval.

## Topic-discovery quality

### All eight questions

{table(['Method','P@5','nDCG@5','MRR@5','Useful/direct slots / 40'],quality)}

Reformulated SPECTER2 had at least one useful/direct paper ranked first for every question under these labels. However, the hand-authored reformulations are topic-informed and constitute an optimistic diagnostic of what improved query handling might achieve. They are not a benchmark of an automatic rewriting model.

The experimental hybrid retains the original sparse search as requested, but equal-weight fusion can promote that branch's less focused results. Its P@5 is lower than either reformulated retriever alone here. That is a finding to validate on new queries, not permission to tune weights on these eight cases.

### Per-question results

Each cell is **P@5 / nDCG@5**. All seven methods are available in the machine-readable metrics; the table emphasizes the query-side and reranking comparison.

{table(['ID','Need','Original dense','Reformulated dense','Experimental hybrid','After TinyBERT'],per)}

### Grade sensitivity

Average P@5, with different minimum grades considered relevant:

{table(['Minimum grade',*[NAMES[mode] for mode in ORDER]],threshold)}

Counting grade-1 background as relevant masks failures to satisfy constraints. The primary threshold remains two. These sensitivity checks do not address shared assessor bias.

### Paired uncertainty

Five thousand paired bootstrap resamples of the **eight questions**, conditional on this chosen set and the automated labels:

{table(['Comparison','Mean Δ nDCG@5','Conditional 95% interval','Wins/ties/losses'],paired)}

Reformulation helps both retrievers in this selected pilot. The reformulated dense-versus-reformulated BM25 comparison does not show a clear top-five winner. These intervals do not account for query-authoring bias or annotation error, and these reused research areas do not form a pristine held-out user sample.

## Candidate coverage: can reranking find something useful?

This table measures only the **preselected known-positive set**, macro-averaged across questions. The set sizes vary from two to three. Other returned papers can be relevant even when no selected paper is found. This is known-answer recovery, not exhaustive relevance recall.

{table(['Method','Known-positive recall@100','Questions with ≥1 at100','Questions with ≥1 at10','Known-positive MRR@10'],coverage)}

The prospective gate was at least one known positive in the rewritten hybrid top 100 for **six of eight questions**. It passed for **all eight**, allowing the reranker trial. Known-positive recovery for reformulated dense/hybrid was **81.3%**, compared with **20.8%** for original dense and **62.5%** for reformulated BM25S.

The reranker receives exactly the rewritten hybrid's top 100, with **no seed insertion, label access or candidate expansion**. It cannot change recall at100 on that fixed set, only ordering. The alternative-document-encoder pilot was conditional on at least three needs still lacking any known positive in those candidates. None did, so that expensive branch was not triggered.

## Concrete successes and failures

1. **Covariate-shift coverage (R03):** original dense P@5 was **0.000**, reformulated dense **1.000**. The explicit statement that inputs change while outcomes conditional on inputs do not was preserved as “covariate shift.” The improvement concerns the same need and stored vectors.
2. **Gradient reconstruction (R02):** original dense P@5 **0.200** rose to **1.000** with “gradient inversion” vocabulary. Reformulated BM25S also scored **1.000**, demonstrating that standard terminology helps lexical as well as dense retrieval.
3. **Deployment adaptation (R06):** original dense P@5 **0.000** rose to **0.600**, while reformulated BM25S reached **1.000**. The TinyBERT reranker reduced the experimental hybrid from **0.400 to 0.000**, despite useful papers being available in the candidates. Candidate coverage alone does not make a reranker suitable.
4. **Denoising constraints (R01):** reformulated dense P@5 **0.800** exceeded the lexical control's **0.600**. Papers requiring unpaired clean examples, repeated noisy captures, or an externally pretrained denoiser did not automatically qualify just because they discussed unsupervised denoising.
5. **Graph bottlenecks (R04):** both reformulated retrievers reached P@5 **1.000**. Their success does not require rebuilding the embeddings; the original wording had spread retrieval over more general GNN propagation problems.
6. **Space-detector noise (R08):** original BM25S and the experimental hybrid already achieved P@5 **1.000**. TinyBERT improved the experimental hybrid's graded nDCG in this case, even while hurting seven of eight questions on nDCG overall. The reranker is not uniformly harmful or uniformly helpful.

## Reranking on your CPU

The separate trial scored **100 existing candidates per question**, 800 query-paper pairs total. Input was the original question, not its reformulation. The same candidate IDs before/after ranking are verified.

{table(['Question','Candidate count','Reranking ms'],[[r['query_id'],r['candidates'],f'{r["rerank_ms"]:.1f}'] for r in timings])}

Median reranking: **{median:.1f} ms**; range **{min(r['rerank_ms'] for r in timings):.1f}–{max(r['rerank_ms'] for r in timings):.1f} ms**. Model loading took **{reranker['load_ms']:.1f} ms**, including any initial cache/download/setup cost, and is excluded from those per-query values. There was one reranking observation per question; these are not production tail-latency measurements.

The TinyBERT trial reduced P@5 by **20 percentage points** from the experimental hybrid. It will not be installed into the live ranking path on the basis of this result. A larger or scientific-domain reranker would be a separate controlled comparison, not an assumed fix.

No end-to-end automatic-rewrite latency is reported: the rewrite text was authored in advance. Adding an LLM, making a second retrieval call and serving new model processes would have costs that this experiment does not measure.

## Resources and data integrity

- The previous fresh-encoding check reproduced 15 saved document vectors with minimum cosine **0.99999994**. The current pilot reused those stored embeddings; it did not rerun a full-corpus model-provenance audit.
- Retrieval source hashes are checked before scoring and match collection. The live API, BM25 index, vector collection and model defaults were unchanged.
- The API stored 16 search runs as usual. Automated relevance labels remain in the report worksheet and were not posted to the interface's manual-judgment database.
- Reranking used a small additional cached cross-encoder checkpoint, without restoring the removed MiniLM embedding setup or changing Python dependencies.
- No new process-tree RAM capacity benchmark was performed. The local CPU timings above are observations from this trial only.

## What to do next

1. **Keep the existing document embeddings.** This experiment recovered useful papers on every need after query-side reformulation; it does not justify corpus-wide regeneration.
2. **Validate a runtime rewriter on a fresh set of user-written questions.** A [draft prompt](../../evaluation/query_rewrite_pilot/rewrite_prompt.md) preserves domain context and constraints while flagging ambiguity. It was not the system measured here. Do not treat these hand-authored rewrites as proven automatic behavior.
3. **Preserve the original query and compare both retrieval views.** The current experimental hybrid keeps raw BM25. The posthoc control suggests reformulated BM25 is also important, but an expanded fusion design should be tested on new questions rather than tuned on these eight.
4. **Do not deploy this TinyBERT reranker.** It added roughly half a second and lowered the measured top-five quality. Candidate availability is sufficient to justify a future better-reranker trial, but is not evidence that reranking will improve results automatically.
5. **Obtain independent assessment before claiming a product-level gain.** Primary sources checked the intended answers; they do not substitute for independent reviewers or real query traffic. Review the 1/2 boundary, especially additional-data assumptions, before model selection.

## Scope and limitations

- Eight deliberately selected needs and topic-informed reformulations make this an optimistic diagnostic. Several research areas were explored earlier; these are not independent held-out topics.
- The same assistant defined the questions, wrote the rewrites and assessed the papers. Labels are provisional automated estimates even though all 203 complete abstracts were read.
- The reformulated BM25 control was added after the initial results; it is explicitly exploratory. Its extra papers were graded without changing any original labels or queries.
- Some original questions admit multiple valid methods. Reformulations can still introduce a favored interpretation, so automatic rewrite fidelity requires a new evaluation.
- Top-five judgments cannot support general top-ten quality or corpus Recall@100. Known-positive recall uses only 18 selected papers and is incomplete by construction.
- The TinyBERT failure says something about this model/query/candidate setup. It does not establish that scientific reranking is ineffective.
- The previous niche stress test had different questions, relevance facets and a top-ten cutoff. Its low scores and this pilot's high P@5 are not a controlled before/after product comparison. The valid paired comparisons here use the same eight needs and cutoff.
- No rewriting or reranking feature was enabled in the browser app. This is a completed offline experiment and a reviewable proposal for the next implementation.

## Fixed questions and reformulations

{qtable}

## Preselected known-positive sources

The papers below were selected before pilot retrieval from their primary-paper evidence. They were not inserted into candidate sets, and their presence in a grading pool does not count as retrieval success.

{seeds}

## Reproducibility and files

- [Protocol and commands](../../evaluation/query_rewrite_pilot/README.md)
- [Frozen questions, facets, answers and experiment gates](queries.frozen.json)
- [Machine-readable quality, paired intervals and known-positive coverage](metrics.json)
- [Per-question metric CSV](per_query_metrics.csv)
- [All judgments and reasons](judgments.csv) and [assessment provenance](assessment/provenance.json)
- [Original/reformulated API responses](runs/), [original/experimental rankings](rankings.json) and [reranked rankings](reranked_rankings.json)
- [Reranker checkpoint provenance and CPU measurements](reranker.json)
- [Initial blinded packets](judging/) and [supplementary control packet](judging/control.md)
- [Collection and completion manifest](manifest.json)

Recompute scores and render this report from the existing data:

```bash
.venv/bin/python scripts/score_query_rewrite_pilot.py
.venv/bin/python scripts/write_query_rewrite_report.py
```

Fresh collection, reranking and pooling use `scripts/run_query_rewrite_pilot.py`; see the protocol before rerunning. A changed query set or model needs a new output directory and review of newly retrieved papers.
'''
    (b/'report.md').write_text(report)
    (b/'README.md').write_text('# Query-side pilot complete\n\n[Report](report.md) · [Metrics](metrics.json) · [Judgments](judgments.csv) · [Protocol](../../evaluation/query_rewrite_pilot/README.md)\n\nEight questions, 16 saved API runs, 203 automated full-abstract assessments. Query-side reformulation helped; the tested TinyBERT reranker hurt quality. This remains an offline, provisional pilot.\n')
    print(b/'report.md')
if __name__=='__main__':main()
