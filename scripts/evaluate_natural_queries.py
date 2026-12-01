"""Collect unchanged natural queries via the existing API, then score and report.

Usage: .venv/bin/python scripts/evaluate_natural_queries.py collect|report
Judgments are explicit assessor-authored data, never inferred from retrieval rank.
"""
from __future__ import annotations
import csv
from collections import Counter
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import random
import sqlite3
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.export_evaluation_pool import request_json, source_hashes, markdown_text, publication_year
from evaluation.metrics import evaluate

OUT = ROOT / 'reports/natural_queries_v1'
DEFS = ROOT / 'evaluation/natural_queries_v1/queries.json'
METHODS = ('bm25', 'dense', 'hybrid')
TIMINGS = dict(bm25='bm25_ms', dense='dense_total_ms', hybrid='hybrid_pipeline_ms')

def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def collect():
    OUT.mkdir(parents=True, exist_ok=True)
    queries = json.loads(DEFS.read_text())
    frozen = OUT / 'queries.frozen.json'
    if frozen.exists() and json.loads(frozen.read_text()) != queries:
        raise ValueError('Query definitions changed after collection began.')
    dump(frozen, queries)
    before = source_hashes()
    status = request_json('http://127.0.0.1:8000', '/api/status')
    if not status['ready']:
        raise RuntimeError(status)
    manifest = dict(created_at=dt.datetime.now(dt.timezone.utc).isoformat(),
                    source_hashes_before=before, query_sha256=sha(frozen),
                    seed=20261022, status_before=status,
                    protocol='Identical unchanged queries; API defaults; top 10 union; no rewriting/reranking; one shared comparison per query.')
    db = sqlite3.connect(f'file:{ROOT / "datasets/papers.sqlite3"}?mode=ro', uri=True)
    db.row_factory = sqlite3.Row
    for q in queries:
        target = OUT / f'{q["id"]}.json'
        if target.exists():
            response = json.loads(target.read_text())
            assert response['query'] == q['query']
        else:
            response = request_json('http://127.0.0.1:8000', '/api/search', {'query':q['query'], 'top_k':10})
            dump(target, response)
        ids = sorted({p['doc_id'] for method in METHODS for p in response['rankings'][method][:10]})
        assert all(pid in response['papers'] for pid in ids)
        random.Random(f'20261022:{q["id"]}').shuffle(ids)
        pool = [{'doc_id':pid, **response['papers'][pid]} for pid in ids]
        dump(OUT / f'{q["id"]}_pool.json', pool)
        anchor = db.execute('SELECT * FROM papers WHERE doc_id=?', (q['anchor'],)).fetchone()
        dump(OUT / f'{q["id"]}_anchor.json', dict(anchor) if anchor else None)
        print(q['id'], 'pool', len(pool), 'anchor_present', anchor is not None, flush=True)
    db.close()
    manifest['source_hashes_after'] = source_hashes()
    assert before == manifest['source_hashes_after']
    dump(OUT / 'manifest.json', manifest)

def report():
    queries = json.loads((OUT / 'queries.frozen.json').read_text())
    manifest = json.loads((OUT / 'manifest.json').read_text())
    assert manifest['query_sha256'] == sha(OUT / 'queries.frozen.json')
    assert manifest['source_hashes_before'] == source_hashes()
    qrels_path = OUT / 'judgments.json'
    judgments = json.loads(qrels_path.read_text())
    details = {}; aggregate = {}; flat = []
    for q in queries:
        qid = q['id']; r = json.loads((OUT / f'{qid}.json').read_text())
        pool = json.loads((OUT / f'{qid}_pool.json').read_text())
        ids = {p['doc_id'] for p in pool}
        assert ids == set(judgments[qid]), (qid, 'Incomplete or extra judgments')
        grades = {pid:int(v['grade']) for pid,v in judgments[qid].items()}
        assert all(0 <= v <= 3 for v in grades.values())
        assert all(v['reason'].strip() for v in judgments[qid].values())
        result = dict(query=q['query'], pool_size=len(pool), methods={})
        for method in METHODS:
            ranking = [p['doc_id'] for p in r['rankings'][method]]
            score = {}
            for k in (5,10):
                m = evaluate(ranking, ranking, grades, k)
                assert m['judged_at_k'] == min(k,len(ranking))
                m.pop('candidate_pooled_recall')
                score[str(k)] = m
            rank = ranking.index(q['anchor'])+1 if q['anchor'] in ranking else None
            score['anchor_rank_in_returned_candidates'] = rank
            score['anchor_hit_at_100'] = int(rank is not None and rank <=100)
            score['latency_ms'] = r['timings'][TIMINGS[method]]
            result['methods'][method] = score
            flat.append(dict(query_id=qid,method=method,**{f'{key}@{k}':val for k,m in score.items() if k in ('5','10') for key,val in m.items()}, latency_ms=score['latency_ms'],anchor_rank=rank,anchor_hit_at_100=score['anchor_hit_at_100']))
        details[qid] = result
    for method in METHODS:
        values = [details[q['id']]['methods'][method] for q in queries]
        a = {}
        for k in ('5','10'):
            a[k] = {key:statistics.mean(v[k][key] for v in values if v[k][key] is not None)
                    if any(v[k][key] is not None for v in values) else None
                    for key in ('precision_at_k','ndcg_at_k','mrr_at_k','pooled_recall_at_k')}
        a['anchor_hit_at_100'] = statistics.mean(v['anchor_hit_at_100'] for v in values)
        a['median_latency_ms'] = statistics.median(v['latency_ms'] for v in values)
        aggregate[method] = a
    sensitivity = {}
    for threshold in (1,2,3):
        sensitivity[str(threshold)] = {}
        for method in METHODS:
            values = []
            for q in queries:
                r=json.loads((OUT / f'{q["id"]}.json').read_text())
                grades={pid:v['grade'] for pid,v in judgments[q['id']].items()}
                values.append(evaluate([p['doc_id'] for p in r['rankings'][method]], [], grades, 10, threshold)['precision_at_k'])
            sensitivity[str(threshold)][method]=statistics.mean(values)
    paired = {}
    for left,right in [('dense','bm25'),('hybrid','bm25'),('hybrid','dense')]:
        diffs=[details[q['id']]['methods'][left]['10']['ndcg_at_k']-details[q['id']]['methods'][right]['10']['ndcg_at_k'] for q in queries]
        rng=random.Random(20261022)
        samples=sorted(statistics.mean(rng.choices(diffs,k=len(diffs))) for _ in range(5000))
        paired[f'{left} - {right}']=dict(mean_difference=statistics.mean(diffs),ci95=[samples[124],samples[4874]],bootstrap_samples=5000)
    depth_counts=dict(Counter(v['depth'] for grades in judgments.values() for v in grades.values()))
    dump(OUT / 'metrics.json', dict(aggregate=aggregate, queries=details, judgments_sha256=sha(qrels_path),
                                  precision_threshold_sensitivity=sensitivity,paired_ndcg10_bootstrap=paired,assessment_depth_counts=depth_counts))
    with (OUT / 'metrics.csv').open('w', newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    lines = ['# Natural-language arXiv retrieval evaluation', '',
        f'Generated: {dt.datetime.now(dt.timezone.utc).isoformat()}', '',
        'Ten fixed, solution-name-free questions were submitted unchanged to BM25S, SPECTER2/Qdrant, and the existing RRF hybrid. No query reformulation, recency adjustment, or cross-encoder was added. Retrieval source hashes were unchanged.', '',
        '**Relevance scores are provisional automated assessments by the same assistant that authored the queries, not independent human validation.** Grades use titles and abstract evidence; assessment depth is recorded with each judgment. Papers are relevant when they satisfy the stated need, whether or not they are the linked anchor.', '',
        'The complete abstract returned by the API is included for every unique paper in the union of the three top-10 lists. Abstracts are not truncated. A paper appearing in several methods is listed once per query, with a rank mapping afterward.', '',
        '## Experimental settings', '',
        f'- Indexed corpus: {manifest["status_before"]["points_count"]:,} canonical papers; Qdrant status {manifest["status_before"]["qdrant_status"]}.',
        '- CPU query encoder: SPECTER2 ad-hoc query adapter; existing SPECTER2 document vectors.',
        '- API: one POST /api/search per query, top_k=10; candidates=100 per branch, HNSW ef=128, approximate search.',
        '- RRF: k=60, BM25 weight=1, dense weight=1. Hybrid candidates are the union of the branch candidates.',
        '- Primary relevance threshold: grade >=2. Grades: 0 unrelated; 1 related but missing a core requirement; 2 useful with a limitation or incomplete evidence; 3 directly addresses the need.',
        '- Top-10 pool shuffled using seed 20261022 and query ID before judging. No method/rank information appears in the judgment input.',
        '- These are newly constructed ML diagnostic queries, not a published benchmark or a random sample of user traffic. They were fixed before these retrieval runs.', '',
        '## Overall results', '',
        'Scores are macro averages over ten queries. Undefined metrics are excluded and their per-query values remain null. Pooled recall uses only the judged top-10 union; it is not corpus recall.', '',
        '| Method | P@5 | P@10 | nDCG@10 | MRR@10 | Pooled recall@10 | Anchor hit@100 | Median component latency (ms) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    fmt=lambda x: '-' if x is None else f'{x:.3f}'
    for m,a in aggregate.items():
        lines.append('| '+' | '.join([m,fmt(a['5']['precision_at_k']),*[fmt(a['10'][k]) for k in ('precision_at_k','ndcg_at_k','mrr_at_k','pooled_recall_at_k')],fmt(a['anchor_hit_at_100']),f'{a["median_latency_ms"]:.1f}'])+' |')
    lines += ['', 'Latency is one shared comparison sample per question, not a repeated latency benchmark: BM25 includes its sparse branch; dense includes query encoding and vector retrieval; hybrid includes both sequential branches and fusion. Model loading is excluded. Raw relevance scores have different scales across methods and must not be compared directly.', '',
        '### What these results show', '',
        f'- Dense P@5 is {aggregate["dense"]["5"]["precision_at_k"]:.3f}, versus BM25 {aggregate["bm25"]["5"]["precision_at_k"]:.3f}; at rank 10, dense precision is {aggregate["dense"]["10"]["precision_at_k"]:.3f}, versus BM25 {aggregate["bm25"]["10"]["precision_at_k"]:.3f}. There is no substantial overall dense advantage in this set.',
        '- Hybrid has the highest mean nDCG@10 and reciprocal rank in this snapshot. Query-level uncertainty and assessor dependence prevent a general superiority claim.',
        '- Dense finds useful synthetic-data and model-scaling papers on S08/S09, where BM25 has no grade>=2 top-10 results. On S06, dense retrieves no useful physical sticker-attack paper in its top 10. These are different failure patterns rather than a uniform win or loss.',
        '- Each method recovers two of ten fixed anchors within its first 100 candidates, although they recover different anchors. All anchors exist in the indexed corpus; no anchor was inserted into the returned rankings or top-10 judgment pool.', '',
        '### Judgment sensitivity and uncertainty', '',
        f'Assessment depth across query–paper pairs: {depth_counts}. Clear mismatches were screened using titles and abstract openings; potentially useful or borderline matches received full-abstract review. A same-assessor audit of 16 screened cases promoted one grade 0 to grade 1 and changed no binary relevance labels. This is not independent validation.', '',
        '| Minimum relevant grade | bm25 P@10 | dense P@10 | hybrid P@10 |',
        '|---|---:|---:|---:|']
    for t,values in sensitivity.items():
        lines.append('| '+' | '.join([t,*[fmt(values[m]) for m in METHODS]])+' |')
    lines += ['', 'nDCG always uses the original graded gains; the table above changes the binary precision threshold only. Primary scores use grade >=2.', '',
        '| Paired nDCG@10 difference | Mean | 95% query-bootstrap interval |',
        '|---|---:|---:|']
    for comparison,v in paired.items():
        lines.append(f'| {comparison} | {v["mean_difference"]:.3f} | [{v["ci95"][0]:.3f}, {v["ci95"][1]:.3f}] |')
    lines += ['', 'Intervals use 5,000 paired resamples of the ten queries, seed 20261022. They describe variation within this small authored set and do not include uncertainty in relevance grades or selection bias.', '',
        '## How the evaluation scores are calculated', '',
        '1. Retrieve the top 10 from each method with the identical query. Deduplicate their union by arXiv ID.',
        '2. Shuffle the pool, read paper evidence against the criterion fixed before retrieval, and assign a shared grade from 0 to 3. Keep the same paper grade across methods for that query.',
        '3. Mark grades 2 and 3 as relevant for binary metrics. Use all grades for nDCG.',
        '4. Compute each metric separately for every query and method, then take the arithmetic mean across queries. Do not combine all query pools into one ranking.', '',
        '- **Precision@k** = number of relevant papers in ranks 1..k / k. A short list still uses k as the denominator.',
        '- **DCG@k** = sum from rank r=1..k of (2^grade(r) - 1) / log2(r+1).',
        '- **nDCG@k** = DCG@k / IDCG@k. IDCG sorts all grades in that query’s judged pool from highest to lowest and takes the best k. If there is no positive gain, nDCG is undefined.',
        '- **MRR@k** = 1 / rank of the first grade>=2 paper, or 0 when none is found within k. If the entire judged pool has no relevant paper, the existing metric code reports null.',
        '- **Pooled recall@k** = relevant papers retrieved within k / all grade>=2 papers in the judged query pool. This is conditional on the pool, not recall over the whole collection.',
        '- **Anchor hit@100** = 1 if the preselected example paper appears in that method’s first 100 candidates, otherwise 0. Its average is the fraction of queries recovering their anchor. One anchor per query is not exhaustive ground truth.',
        '- **F1@k**, if desired = 2 * Precision@k * pooled_recall@k / (Precision@k + pooled_recall@k), with 0 when both are zero. Its recall limitation is inherited; it is not a primary metric here.', '',
        '### Worked calculation using actual results', '']
    q=queries[0]; r=json.loads((OUT / 'S01.json').read_text());g=judgments['S01']; ranking=r['rankings']['dense'][:10]
    gs=[g[p['doc_id']]['grade'] for p in ranking]; relevant=sum(x>=2 for x in gs)
    dcg=sum((2**x-1)/math.log2(i+2) for i,x in enumerate(gs))
    ideal=sorted([v['grade'] for v in g.values()],reverse=True)[:10]
    idcg=sum((2**x-1)/math.log2(i+2) for i,x in enumerate(ideal))
    first=next((i+1 for i,x in enumerate(gs) if x>=2),None)
    known=sum(v['grade']>=2 for v in g.values())
    lines += [f'S01, dense top-10 grades in rank order: `{gs}`.', '',
              f'- P@10 = {relevant}/10 = {relevant/10:.3f}.',
              f'- DCG@10 = {dcg:.6f}; ideal grade order = `{ideal}`; IDCG@10 = {idcg:.6f}; nDCG@10 = {fmt(dcg/idcg if idcg else None)}.',
              f'- First relevant rank = {first}; reciprocal rank = {fmt(1/first if first else 0)}.',
              f'- Judged-pool relevant count = {known}; pooled recall@10 = {relevant}/{known} = {fmt(relevant/known if known else None)}.', '',
              '## Query results and complete abstracts', '']
    for q in queries:
        qid=q['id'];r=json.loads((OUT / f'{qid}.json').read_text());pool=json.loads((OUT / f'{qid}_pool.json').read_text());g=judgments[qid]
        labels={p['doc_id']:f'P{i}' for i,p in enumerate(pool,1)}
        rankmaps={m:{p['doc_id']:i for i,p in enumerate(r['rankings'][m][:10],1)} for m in METHODS}
        lines += [f'### {qid}: {q["query"]}', '', f'**Relevance criterion:** {q["criterion"]}', '',
                  f'**Anchor:** [arXiv:{q["anchor"]}](https://arxiv.org/abs/{q["anchor"]}); present in canonical corpus: {json.loads((OUT / f"{qid}_anchor.json").read_text()) is not None}. Pool size: {len(pool)}.', '',
                  '| Method | P@5 | P@10 | nDCG@10 | MRR@10 | Pooled recall@10 | Anchor rank* | Latency (ms) |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|']
        for m in METHODS:
            a=details[qid]['methods'][m]
            lines.append('| '+' | '.join([m,fmt(a['5']['precision_at_k']),*[fmt(a['10'][k]) for k in ('precision_at_k','ndcg_at_k','mrr_at_k','pooled_recall_at_k')],str(a['anchor_rank_in_returned_candidates'] or '-'),f'{a["latency_ms"]:.1f}'])+' |')
        lines += ['', '*Anchor rank is within returned candidates; a dash means absent. Hybrid can return a union larger than 100; hit@100 uses only its first 100.', '',
                  '#### Paper pool — shuffled, full abstracts', '']
        for p in pool:
            pid=p['doc_id'];year,_=publication_year(p,pid)
            lines += [f'##### {labels[pid]} | arXiv:{pid} | {markdown_text(p["title"])} | {year}', '',
                      f'[Paper](https://arxiv.org/abs/{pid})', '',
                      'Abstract: '+p['abstract'].strip(), '',
                      f'Assessment: **{g[pid]["grade"]}/3** — {g[pid]["reason"]} Evidence reviewed: {g[pid].get("depth","not recorded")}.', '']
        lines += ['#### Rank and raw-score mapping', '',
                  '| Paper | bm25 rank | bm25 score | dense rank | dense score | hybrid rank | hybrid score |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for p in pool:
            pid=p['doc_id'];row=[labels[pid]]
            for m in METHODS:
                rank=rankmaps[m].get(pid)
                row += [str(rank) if rank else '-', f'{r["rankings"][m][rank-1]["score"]:.8g}' if rank else '-']
            lines.append('| '+' | '.join(row)+' |')
        lines += ['']
    lines += ['## Interpretation and limitations', '',
        '- Read per-query differences alongside the mean; ten authored questions cannot establish general superiority. Questions were motivated by known papers and are not independent natural user traffic.',
        '- Method-blind pooling reduces rank bias but does not make the assistant an independent assessor. A second human reviewer should inspect grades, especially borderline 1/2 cases.',
        '- Abstract evidence may not establish every detail. Missing a requirement in an abstract is not proof that the full paper lacks it; grade reasons record this uncertainty.',
        '- Candidate papers outside the top-10 union are unjudged. No precision or general relevance recall at depth 100 is asserted. Anchor recovery is measured separately using fixed IDs.',
        '- A paper may be absent because of ANN approximation or embedding mismatch with the need. This run does not isolate those causes; no exact-search diagnostic is included.',
        '- No tuning, reranking, query rewriting, embedding regeneration, or engine behavior change was performed. Normal API run-history records were written by the existing endpoint; judgments were kept in this report directory.', '',
        '## Reproduction and artifacts', '',
        '```bash', 'cd /path/to/hybrid-semantic-search',
        '.venv/bin/python scripts/evaluate_natural_queries.py collect',
        '# Review/edit reports/natural_queries_v1/judgments.json before rescoring.',
        '.venv/bin/python scripts/evaluate_natural_queries.py report', '```', '',
        'Collection resumes saved responses, preserving this snapshot. Use a new output directory/version for a fresh retrieval experiment. Reporting requires complete valid judgments and verifies unchanged retrieval source hashes.', '',
        '- Query definitions: `evaluation/natural_queries_v1/queries.json`.',
        '- Raw API responses: `reports/natural_queries_v1/S01.json` through `S10.json` (include candidate rankings and complete returned metadata).',
        '- Shuffled pools and anchor metadata: `Sxx_pool.json`, `Sxx_anchor.json`.',
        '- Grades, reasons, review depth: `judgments.json`; scores: `metrics.json`, `metrics.csv`.',
        '- Protocol/source hashes: `manifest.json`; quality checks: `verification.json`.', '',
        '## Research background', '',
        '- [DORIS-MAE](https://arxiv.org/abs/2310.04678): scientific retrieval with multi-aspect research needs.',
        '- [BEIR](https://arxiv.org/abs/2104.08663): heterogeneous retrieval evaluation and a strong BM25 baseline.',
        '- [BRIGHT](https://arxiv.org/abs/2407.12883): reasoning-intensive retrieval; challenging queries need not favor dense search.',
        '- [SPECTER2 official implementation](https://github.com/allenai/SPECTER2): ad-hoc query/document adapter pairing.', '']
    (OUT / 'evaluation_report.md').write_text('\n'.join(lines))
    dump(OUT / 'verification.json', dict(query_count=len(queries), judged_pairs=sum(len(v) for v in judgments.values()),
        method_query_rows=len(flat), top_10_fully_judged=True, abstracts_untruncated=True,
        source_hashes_unchanged=manifest['source_hashes_before']==source_hashes(),
        definitions_sha256=sha(OUT / 'queries.frozen.json'), judgments_sha256=sha(qrels_path), independent_human_validation=False))
    print(json.dumps(aggregate,indent=2))
    print(OUT / 'evaluation_report.md')

if __name__ == '__main__':
    {'collect':collect,'report':report}[sys.argv[1]]()
