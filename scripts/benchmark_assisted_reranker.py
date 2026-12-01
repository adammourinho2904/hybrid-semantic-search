"""Measure MiniLM-L6 on the saved Gemini-assisted hybrid candidate lists."""
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.reranker import Reranker

SOURCE = ROOT / 'evaluation/reformulation_24_2026'
PRIOR = ROOT / 'evaluation/arxiv_benchmark_assessment_2026'
OUTPUT = ROOT / 'reports/assisted_reranker'


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main():
    spec = importlib.util.spec_from_file_location('benchmark_metrics', PRIOR / 'compute_metrics.py')
    metrics = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(metrics)
    metrics.selftest()
    labels = {}
    for record in jsonl(PRIOR / 'judgments.jsonl') + jsonl(SOURCE / 'novel_judgments.jsonl'):
        labels.setdefault(record['query_id'], {})[record['arxiv_id']] = record['grade']
    papers = {record['arxiv_id']: record for record in jsonl(SOURCE / 'retrieved_papers.jsonl')}
    queries = json.loads((SOURCE / 'queries.json').read_text())
    lists = {row['query_id']: row['results'] for row in jsonl(SOURCE / 'results.jsonl')
             if row['mode'] == 'reformulated_hybrid'}
    torch.set_num_threads(4)
    start = time.perf_counter()
    model = Reranker('minilm_l6')
    model.score(queries[0]['query_text'], [papers[lists[queries[0]['query_id']][0]['arxiv_id']]])
    load_seconds = time.perf_counter() - start
    rows = []
    keys = ['P@10', 'nDCG@10', 'RR@10', 'pooled_Recall@20']
    for query in queries:
        qid = query['query_id']
        candidates = [{'doc_id': hit['arxiv_id'], 'score': hit['raw_score']} for hit in lists[qid]]
        original_ids = [hit['doc_id'] for hit in candidates]
        assert len(original_ids) == len(set(original_ids)) == 20
        timings = []
        for _ in range(2):
            tick = time.perf_counter()
            ranked = model.rerank(query['query_text'], candidates, papers)
            timings.append(time.perf_counter() - tick)
        final_ids = [hit['doc_id'] for hit in ranked]
        assert set(final_ids) == set(original_ids)
        pool = list(labels[qid].values())
        baseline = metrics.metrics([labels[qid][pid] for pid in original_ids], pool, 10)
        reranked = metrics.metrics([labels[qid][pid] for pid in final_ids], pool, 10)
        recall = metrics.metrics([labels[qid][pid] for pid in final_ids], pool, 20)['pooled_Recall@20']
        baseline['pooled_Recall@20'] = reranked['pooled_Recall@20'] = recall
        rows.append(dict(query_id=qid, topic=query['group_id'], wording=query['variant'],
                         baseline=baseline, reranked=reranked, seconds=timings,
                         input_ids=original_ids, reranked_hits=ranked))
        print(qid, f'{np.median(timings):.2f}s', flush=True)
    rng = np.random.default_rng(42)
    report = []
    for group in ['natural', 'expert', 'all']:
        subset = [row for row in rows if group == 'all' or row['wording'] == group]
        topics = sorted({row['topic'] for row in subset})
        scores = {kind: {key: float(np.mean([row[kind][key] for row in subset])) for key in keys}
                  for kind in ['baseline', 'reranked']}
        deltas = np.array([np.mean([row['reranked']['nDCG@10'] - row['baseline']['nDCG@10']
                                    for row in subset if row['topic'] == topic]) for topic in topics])
        draws = rng.integers(0, len(topics), (10000, len(topics)))
        scores['ndcg_delta_ci95'] = np.quantile(deltas[draws].mean(axis=1), [.025, .975]).tolist()
        report.append(dict(group=group, **scores))
    timings = [seconds for row in rows for seconds in row['seconds']]
    summary = dict(model=model.provenance, warmup_seconds=load_seconds, threads=4,
                   median_seconds=float(np.median(timings)), p95_seconds=float(np.quantile(timings, .95)),
                   groups=report, rows=rows)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / 'results.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({k: v for k, v in summary.items() if k != 'rows'}, indent=2))


if __name__ == '__main__':
    main()
