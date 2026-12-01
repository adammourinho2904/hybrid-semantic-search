"""Render the niche evaluation using the structure of reports/evaluation_report.md.

Only reads saved measurements and assessments. Does not run retrieval or change labels.
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = {'bm25': 'BM25S', 'dense': 'SPECTER2', 'rrf': 'Hybrid RRF'}
FIELDS = ('precision_at_k', 'ndcg_at_k', 'mrr_at_k', 'pooled_recall_at_k')


def fmt(value):
    return 'undefined' if value is None else f'{value:.3f}'


def table(headers, rows):
    def clean(value):
        return str(value).replace('|', '\\|').replace('\n', ' ')
    return '\n'.join(['| ' + ' | '.join(map(clean, headers)) + ' |',
                     '| ' + ' | '.join('---' for _ in headers) + ' |',
                     *['| ' + ' | '.join(map(clean, row)) + ' |' for row in rows]])


def percentile(values, fraction):
    """Linear interpolation between adjacent sorted samples, for descriptive timings."""
    ordered = sorted(values)
    position = (len(ordered)-1)*fraction
    lower = int(position)
    upper = min(lower+1, len(ordered)-1)
    return ordered[lower] + (ordered[upper]-ordered[lower])*(position-lower)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'reports/niche_v2')
    args = parser.parse_args()
    base = args.output
    load = lambda name: json.loads((base/name).read_text())
    data = load('topics.frozen.json')
    metrics = load('metrics.json')
    provenance = load('assessment/provenance.json')
    manifest = load('manifest.json')
    ann = load('ann_diagnostic/quality.json')
    sensitivity = load('sensitivity.json')
    assert hashlib.sha256((base/'judgments.csv').read_bytes()).hexdigest() == provenance['judgments_sha256']
    labels = list(csv.DictReader((base/'judgments.csv').open()))
    assert len(labels) == 710 and all(row['grade'] in ('0', '1', '2', '3') for row in labels)
    rows = [row for row in metrics['per_query'] if row['k'] == 10]
    runs = {query['id']: load('runs/'+query['id']+'.json')
            for topic in data['topics'] for query in topic['queries']}
    date = dt.datetime.fromisoformat(manifest['assessment_completed_at']).astimezone(
        dt.timezone(dt.timedelta(hours=5, minutes=30))).strftime('%d %B %Y, %H:%M IST')

    def quality(split='all', variant=None):
        selected = [r for r in rows if (split == 'all' or r['split'] == split)
                    and (variant is None or r['variant'] == variant)]
        result = []
        for mode, name in NAMES.items():
            group = [r for r in selected if r['mode'] == mode]
            result.append([name, len(group), *[fmt(statistics.mean(r[field] for r in group)) for field in FIELDS]])
        return table(['Method', 'Queries', 'P@10', 'nDCG@10', 'MRR@10', 'Pooled recall@10'], result)

    query_rows = []
    for topic in data['topics']:
        for query in topic['queries']:
            values = {r['mode']: r for r in rows if r['query_id'] == query['id']}
            query_rows.append([query['id'], query['text'],
                               *[fmt(values[mode]['precision_at_k'])+' / '+fmt(values[mode]['ndcg_at_k']) for mode in NAMES]])
    paired_rows = []
    for row in metrics['paired_comparisons']:
        if row['split'] == 'test' and row['k'] == 10 and row['metric'] == 'ndcg_at_k':
            low, high = row['ci95_topic_bootstrap']
            paired_rows.append([row['variant'], row['comparison'], f'{row["mean_delta"]:+.3f}',
                                f'{low:+.3f} to {high:+.3f}', f'{row["wins"]} / {row["ties"]} / {row["losses"]}'])
    threshold_rows = []
    for threshold, label in [(1, '1–3: includes background'), (2, '2–3: primary setting'), (3, '3 only: strict direct relevance')]:
        threshold_rows.append([label, *[fmt(next(r for r in sensitivity if r['split'] == 'all' and r['mode'] == mode)
                                           ['precision_by_minimum_grade'][str(threshold)]) for mode in NAMES]])
    collapsed_rows = [[NAMES[r['mode']], fmt(r['ndcg_background_gain_zero'])]
                      for r in sensitivity if r['split'] == 'test']
    counts = []
    for topic in data['topics']:
        counts.append([topic['id'], topic['name'], topic['split'],
                       *[round(sum(r['precision_at_k']*10 for r in rows if r['topic'] == topic['id'] and r['mode'] == mode))
                         for mode in NAMES]])
    ann_rows = [[r['query_id'], f'{r["overlap"]*100:.0f}%', fmt(r['ann']['precision_at_k']),
                 fmt(r['exact']['precision_at_k'])] for r in sorted(ann['queries'], key=lambda r: r['query_id'])]
    exact_quality = [[label, *[fmt(ann['means'][mode][field]) for field in FIELDS[:3]]]
                     for mode, label in [('ann', 'HNSW ef=128'), ('exact', 'Exact vector search')]]
    timing_rows = []
    for field, label in [('bm25_ms', 'BM25S'), ('dense_total_ms', 'SPECTER2'),
                         ('hybrid_pipeline_ms', 'Hybrid RRF'), ('query_encoding_ms', 'Query encoding'),
                         ('metadata_ms', 'Metadata'), ('comparison_total_ms', 'Comparison total')]:
        values = [r['timings'][field] for r in runs.values()]
        timing_rows.append([label, len(values), f'{statistics.median(values):.1f}',
                            f'{percentile(values, .95):.1f}', f'{max(values):.1f}'])
    hybrid_median = statistics.median(r['timings']['hybrid_pipeline_ms'] for r in runs.values())
    report = f'''# arXiv hybrid search: autonomous evaluation report

**Plain-language niche research queries — version 2**

Evaluated: **{date}**. Hardware: the user's **Intel Core i5-1335U, 16 GB RAM**, CPU inference, local Qdrant. This is a diagnostic evaluation of the existing prototype, using provisional automated relevance assessments rather than independently validated human judgments.

## Main finding

**Removing specialist terminology did not produce a SPECTER2 advantage in this test. All three methods struggled with the narrower research needs.** Across the **24 formulations of the eight test topics**, automated P@10 was **0.042 for BM25S, 0.013 for SPECTER2, and 0.025 for hybrid RRF**. On all 36 queries, all three methods returned no useful/direct paper in their top ten for **25 queries**.

Exact vector search did not improve dense precision or MRR on the 12 brief queries checked. Approximate indexing therefore does not appear to explain most of the misses in that subset. This is evidence about the current system on a deliberately difficult diagnostic, not proof that keyword retrieval is generally superior.

The **710 topic–paper assessments and their reasons** are saved for review. Most clear off-topic results were screened from titles and abstract openings; plausible matches received complete-abstract review. The same assistant authored the queries and judged the results. Treat these scores as provisional debugging evidence, not a gold-standard benchmark. Every displayed test-set nDCG comparison interval crosses zero.

## What was tested

- **12 narrow research topics × three formulations = 36 queries**: a brief need, a descriptive question and a concrete scenario. Method names, acronyms and distinctive research phrases were deliberately avoided in the retrieval text.
- Topics cover machine learning, statistics, astrophysics, quantum physics and mechanics. Their required facets and nearby misses were fixed before retrieval. An independently selected paper per topic establishes that the research need exists in the corpus.
- **Four development topics**: N01, N04, N09 and N12. **Eight test topics**: the remainder. This is an author-designed split, not a hidden external benchmark; three formulations of one topic are related observations.
- Corpus: **3,215,242 canonical papers**, drawn from 3,215,335 source rows. The 93 duplicate occurrences use the final source occurrence. BM25S uses a matching canonical eligibility mask; its original scoring statistics were not rebuilt.
- BM25S: existing full index, English stemming/stopword handling, title repeated twice plus abstract. No title-lookup, author-search or query-expansion feature was added.
- Dense: SPECTER2 base plus the adhoc-query adapter on CPU, cosine search over existing **768-dimensional float16** paper embeddings.
- Hybrid: equal-weight RRF, constant **60**, **100 candidates per branch**, default HNSW ef **128**. Primary queries used approximate vector search; the later brief-query diagnostic used the existing `exact=True` option.
- All primary requests used the existing **POST /api/search** comparison path. The research rubric was stored as intent for traceability; only the query text was tokenized and encoded for retrieval.
- Qdrant reported **green**, **3,215,242 points and indexed vectors**, optimizer status **ok** at collection start and end. The current API has no recency ranker or cross-encoder reranker; neither was simulated.

### Judgment protocol

For each topic, the pool is the deduplicated union of the **top ten from all three methods across all three formulations**, plus its preselected existence anchor. This produced **710 topic–paper pairs**. Papers were deterministically shuffled and presented without method names, ranks or scores. One shared relevance assessment per topic–paper pair makes the ideal ranking consistent across the topic's formulations.

Grades are **0 unrelated, 1 background or missing a required facet, 2 useful with a minor limitation, 3 directly addresses all required facets**. Binary precision and MRR use grades 2–3. nDCG uses gains `2**grade - 1`; background-only papers can therefore yield nonzero nDCG even when precision is zero. Pooled recall uses the judged topic union, not exhaustive relevance across arXiv.

The assessment depth was **545 title/abstract-opening screens, 164 complete-abstract assessments and one grade based on a further full-text check**. A seeded audit examined two screened negatives per topic: **24 complete abstracts**. Four grades changed from unrelated to background; none changed to useful/direct. This was a check by the same assessor, not independent validation. It cannot rule out missed positives elsewhere.

All frozen pool entries now have labels, but that does not make the labels human-validated. The full-paper check identified a speckle-denoising method that fits **32-frame windows**; it was downgraded because it does not satisfy the standalone one-observation-per-scene requirement. The decision is documented in the [assessment audit](assessment/audit_changes.json) and its [linked source](https://arxiv.org/html/2608.06574).

## Topic-discovery quality

### All 36 query formulations

{quality()}

BM25S returned **23 useful/direct papers out of 360 displayed slots**, SPECTER2 **8/360**, and hybrid **19/360**. At least one useful/direct result appeared for **8/36 BM25S queries, 5/36 dense queries and 8/36 hybrid queries**. These are query-specific result slots; repeated appearances are not independent paper judgments.

These all-topic averages include development topics. Spacecraft laser-noise cancellation, N09, accounts for **13 of BM25S's 23 relevant slots**, so a single topic strongly influences that average.

### The eight test topics: primary comparison

{quality('test')}

Each method has 24 queries here: three formulations of eight research needs. The averages summarize the diagnostic; they should not be interpreted as 24 independent topics. No settings were tuned against these labels during the evaluation.

### Results by wording on test topics

#### Brief research needs

{quality('test', 'brief')}

#### Descriptive questions

{quality('test', 'description')}

#### Concrete scenarios

{quality('test', 'scenario')}

All eight test scenarios had **zero useful/direct matches in the top ten for every method** under these labels. Their nonzero nDCG comes from background papers. Longer descriptions did not reliably preserve the intended research meaning in retrieval.

### Per-query topic results

Each method cell is **P@10 / nDCG@10**. Development topics are N01, N04, N09 and N12; all other IDs are test topics. The actual query text is shown so the metrics can be interpreted alongside its specificity and wording.

{table(['ID', 'Query', 'BM25S', 'SPECTER2', 'Hybrid'], query_rows)}

### Robustness to judgment threshold

Average P@10 across all 36 formulations:

{table(['Grades considered relevant', 'BM25S', 'SPECTER2', 'Hybrid'], threshold_rows)}

Counting topical background as relevant makes all methods look better. It does not answer whether they satisfy the stated constraints. The primary threshold stays at grades 2–3; it was not loosened after seeing poor results.

Setting grade-1 background gain to zero also changes nDCG. On the test topics, the averages become:

{table(['Method', 'nDCG@10, no background gain'], collapsed_rows)}

These checks quantify sensitivity to the grade definition, but they cannot replace inter-assessor agreement. Borderline judgments remain reviewable in the worksheet.

### Paired uncertainty

Exploratory **5,000-resample topic bootstrap**, separately within each formulation, with eight topic pairs per comparison:

{table(['Formulation', 'Comparison', 'Mean Δ nDCG@10', 'Conditional 95% interval', 'Wins / ties / losses'], paired_rows)}

All intervals cross zero. They condition on the selected topics and automated labels and do not include annotation error. Dense can win on more individual topics while losing the average because the magnitude of losses matters; small gains from background-only results are weaker evidence than direct matches.

## Concrete successes and failures

1. **Combining learned skills is a local dense-search success.** For N04-brief, “Combine abilities by adding the weight changes of programs taught from the same starting point,” dense P@10 was **0.300**, versus **0.000** BM25S and **0.200** hybrid. Dense ranked *LoRA Soups* (`2410.13025`) first and *When Do Task Vectors Interfere?* (`2608.09490`) third. BM25S instead ranked introductory programming and teaching papers. This shows semantic matching helping on one formulation, not general superiority.
2. **Single-observation denoising exposes the difference between related work and satisfying constraints.** For N02-description, BM25S P@10 was **0.300**, dense **0.000**, hybrid **0.200**. BM25S ranked the SAR despeckling method (`1912.06295`) first. Dense's top three included program induction, image manipulation and *Noise2Noise* (`1803.04189`). The latter is closely related but needs paired noisy training targets, violating the stated one-observation constraint. Hybrid also ranked this background paper first.
3. **Spacecraft noise cancellation strongly favors keywords in one development case.** N09-brief gave BM25S P@10 **1.000**, dense **0.000**, hybrid **0.600**. BM25S's leading papers included *Second-Generation Time-Delay Interferometry* (`2212.05967`) and *Higher-order Time-Delay Interferometry* (`2307.07585`). Dense drifted into generic measurement averaging, ionospheric corrections and radio-array timing. Ordinary words such as “spacecraft,” “delayed” and “fluctuations” still provide useful lexical evidence.
4. **A useful dense result can be present without being well ordered.** For N01-description, dense found *Certified Data Removal from Machine Learning Models* (`1911.03030`) at rank three, but first returned bitstring record values and arithmetic transformers. P@10 was **0.100**, versus **0.000** BM25S and **0.100** hybrid. Matching some words about numbers or records is not sufficient for the deletion need.
5. **Five research needs failed across every formulation and method.** N05, N06, N07, N11 and N12 had no useful/direct top-ten result: transport-based domain adaptation, coverage under input-distribution change, source-free confidence-based adaptation, unusual-state quantum revivals and protected soft mechanical edges. Their seed papers exist locally, so absence of these research needs from the corpus is not an explanation.

Relevant result slots over the three formulations of each topic, out of 30 per method:

{table(['ID', 'Research need', 'Split', 'BM25S', 'SPECTER2', 'Hybrid'], counts)}

The [saved API runs](runs/), [blinded paper packets](judging/) and [grades with reasons](judgments.csv) make these examples auditable.

## Known-paper discovery diagnostic

**None of the 12 selected existence anchors appeared in any primary top-ten ranking.** Success@10 was therefore **0/36 query formulations for every method**. All anchors were confirmed in the local canonical corpus and were added to the grading pools even when retrieval missed them.

This was a research-need search, not a set of exact-title or author lookup questions. Missing the selected anchor does not mean every returned paper is irrelevant; another paper can satisfy the need. Conversely, adding an anchor to a pool does not grant any method a retrieval hit. The previous report's Attention/BERT/ResNet lookup experiment was not rerun here.

## HNSW accuracy versus exact vector search

The follow-up tested the **12 brief queries** through the same API with `exact=True`. Mean top-ten ANN/exact agreement was **95%**, ranging from **80% to 100%**. This measures nearest-neighbor agreement, not research relevance.

{table(['Query', 'ANN/exact top-10 overlap', 'ANN P@10', 'Exact P@10'], ann_rows)}

Five exact-result papers were outside the frozen primary pools. They were assessed separately from complete abstracts and all received grade zero. The primary 710-pair pool and its metrics were preserved. With these additional diagnostic labels, dense quality on the 12 brief queries was:

{table(['Dense search', 'P@10', 'nDCG@10', 'MRR@10'], exact_quality)}

Precision and MRR were unchanged. Exact nDCG changed only from **0.170027 to 0.169803**, which rounds to the same three-decimal score. The evidence points away from ANN approximation as the main cause of weak relevance in this subset. It does not prove the encoder is misconfigured, and the longer formulations were not checked with exact search.

The old report's ef=128/256/512 sweep was not repeated. ANN and exact requests here occurred at different times, so their timings are not compared as a controlled speed benchmark. Full diagnostic records are in [quality.json](ann_diagnostic/quality.json) and [the five extra assessments](ann_diagnostic/additional_judgments.csv).

## Latency on your CPU

The saved primary API comparisons contain **one measurement per query**, or **36 samples per component**. Each call shares BM25, dense and fusion branches; hybrid time sums those sequential branches. Query order was seeded and shuffled, but there were no repeated latency passes or concurrent-load tests in this run.

{table(['Component', 'Samples', 'Median ms', 'Descriptive p95 ms', 'Maximum ms'], timing_rows)}

The recorded median hybrid pipeline was **{hybrid_median/1000:.2f} seconds**, excluding metadata hydration. These are descriptive observations from the saved run, not a stable production latency guarantee. Query length, cache state, background work and the already-resident service affect them. They should not be compared directly with the previous report's repeated short-query timings or its separate warm ANN microbenchmark.

## Resources and data integrity

- No fresh process-tree RAM, CPU-load or disk-throughput sampling was performed for this run. The previous report's resource peaks are not relabeled as new measurements.
- Collection recorded both indexes covering **3,215,242 canonical papers**, with Qdrant green and optimizer status ok at start and end. The initial and final statuses are saved in the manifest.
- Retrieval source hashes remained unchanged. This report refresh reads existing results and labels; it does not rerun searches, alter the engine or change the relevance judgments.
- Existing float16 embeddings were reused. No embeddings were regenerated and no new full chunk-integrity audit was run; the earlier verification remains a separate artifact.
- Raw responses retain query-adapter/model provenance, effective retrieval settings, ordered raw scores and component timings. They cannot retrospectively prove an unavailable document-generation revision.
- The assessment worksheet hash is checked against provenance before rendering. The five extra exact-search assessments remain separate from the primary pool.

## Recommended next steps

1. **Review the provisional labels independently before choosing a winner or tuning weights.** Prioritize grades 1/2, the five all-method failure topics and a stratified sample of screened negatives. The same-assessor audit is useful but insufficient as validation.
2. **Keep recognizable domain context while avoiding method names in the next test set.** “Numerical corrections,” “program” and “ripples in space” can introduce meanings beyond the intended research problem. Ask independent users to describe real needs without showing them seed-paper abstracts. Preserve the present stress test rather than rewriting its queries after seeing scores.
3. **Test another query/scientific encoder in a controlled pilot before considering corpus-wide regeneration.** The exact-search check did not repair relevance. It supports investigating model/task fit, but does not demonstrate a float16 fault or justify regenerating millions of embeddings immediately.
4. **Evaluate reranking separately once candidate coverage is established.** Several results include useful papers at lower positions, but reranking cannot rescue a paper absent from the candidate set. The current API has no cross-encoder, and this evaluation supplies no reranker quality or latency result.
5. **Keep discovery, known-paper lookup and wording stress tests as separate evaluation tracks.** Combine their findings for product decisions without treating them as interchangeable or averaging different cutoffs and relevance definitions.

The current evidence identifies weak handling of indirect, constraint-heavy descriptions. It does not support a claim that dense retrieval must win, that BM25S is generally best, or that the embedding corpus needs to be regenerated.

## Scope and limitations

- This is a small, seed-informed, author-designed diagnostic. The same assistant constructed and assessed it; no independent human labeling or real-user sampling was performed.
- Specialist terms were intentionally removed. The shared rubric can be more specific than a short query makes explicit, so a plausible alternate interpretation may be penalized. This is a stress-test limitation, not proof that every failure is an encoder defect.
- Most clear negatives received title/abstract-opening screening rather than complete-abstract review. The negative audit covered 24 items and changed four to background. Remaining false negatives or grade inconsistencies cannot be ruled out.
- Grades are provisional automated judgments. Conditional bootstrap intervals account for resampling topics within a formulation, not grading error; all displayed intervals cross zero.
- Three formulations share one topic pool and labels. They are not 36 independent research needs. Development topics affect the all-query averages; test-only results are reported separately.
- Top-ten pool coverage supports the saved top-ten metrics, not exhaustive corpus recall or candidate Recall@100. Newly retrieved papers must be judged before scoring a new configuration.
- All anchors missed the primary top ten, but exact-title lookup was not tested. No author search, query expansion, alternative encoder, recency ranker or reranker was evaluated.
- Earlier and current scores differ in queries, scope, cutoff and judged pool. The previous broad-topic P@5 and this narrow-topic P@10 are **not** a controlled before/after comparison.
- Automated grades were not posted to the interface's manual-judgment database. The original indexes and retrieval configuration were unchanged.

## Reproducibility and files

- [All query texts and protocol](../../evaluation/niche_v2/README.md)
- [Frozen topic definitions and relevance facets](topics.frozen.json)
- [Primary grades and reasons](judgments.csv)
- [Assessment provenance and review-depth counts](assessment/provenance.json)
- [Negative audit and grade changes](assessment/audit_changes.json), [audited evidence](assessment/negative_audit.json), and [additional source checks](assessment/fulltext_checks.txt)
- [Machine-readable metrics, paired intervals, P@5/10 and wording effects](metrics.json)
- [Threshold and background-gain sensitivity](sensitivity.json)
- [Raw primary API runs](runs/) and [shuffled judging packets](judging/)
- [ANN agreement summary](ann_diagnostic/summary.json), [exact-search quality](ann_diagnostic/quality.json) and [additional diagnostic labels](ann_diagnostic/additional_judgments.csv)
- [Collection status, settings and source hashes](manifest.json)
- [Completed artifact verification](assessment/verification.json)

Commands from the project root:

```bash
# Recompute metrics from the saved rankings and the existing judgments:
.venv/bin/python scripts/evaluate_niche.py score --output reports/niche_v2

# Render this report in the same structure as the earlier evaluation report:
.venv/bin/python scripts/report_niche_results.py --output reports/niche_v2
```

The renderer uses the saved sensitivity and exact-diagnostic artifacts as well as the main metrics. If labels are revised, recompute those dependent artifacts and update their provenance before publishing a revised assessment. A fresh retrieval configuration requires a new output directory, an expanded pool and assessment of new results.
'''
    (base/'report.md').write_text(report)
    print(base/'report.md')


if __name__ == '__main__':
    main()
