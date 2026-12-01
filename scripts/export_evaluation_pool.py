"""Export method-blinded paper pools through the existing Search Lab API.

Does not implement retrieval, fusion, recency ranking, or reranking. A single API
comparison shares measured retrieval branches; exported latencies retain those
component meanings rather than pretending to be independent endpoint timings.
"""
from __future__ import annotations
import argparse
import datetime as dt
from email.utils import parsedate_to_datetime
import hashlib
import html
import json
import math
from pathlib import Path
import random
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
MODES = ('bm25', 'dense', 'rrf', 'rrf_rerank')
MODE_MAP = {'bm25': 'bm25', 'dense': 'dense', 'rrf': 'hybrid', 'rrf_rerank': 'rrf_rerank'}
LATENCY_MAP = {'bm25': 'bm25_ms', 'dense': 'dense_total_ms', 'rrf': 'hybrid_pipeline_ms'}
QUERIES = [
    ('Q01', 'keyword', 'LoRA low-rank adaptation'),
    ('Q02', 'keyword', 'FlashAttention IO-aware'),
    ('Q03', 'keyword', 'BEIR benchmark zero-shot retrieval'),
    ('Q04', 'natural_language', 'making large language models cheaper to fine-tune'),
    ('Q05', 'natural_language', 'how to stop neural networks forgetting old tasks'),
    ('Q06', 'natural_language', 'generating images by gradually removing noise'),
    ('Q07', 'natural_language', 'letting a language model look things up before answering'),
    ('Q08', 'technical_phrase', 'BERT-based dense retrieval for open-domain question answering'),
    ('Q09', 'technical_phrase', 'contrastive learning for sentence embeddings SimCSE'),
    ('Q10', 'technical_phrase', 'reinforcement learning from human feedback alignment'),
    ('Q11', 'exact_title', 'Language Models are Few-Shot Learners'),
    ('Q12', 'exact_title', 'Denoising Diffusion Probabilistic Models'),
    ('Q13', 'exact_title', 'Learning Transferable Visual Models From Natural Language Supervision'),
    ('Q14', 'broad_topic', 'large language model agents'),
    ('Q15', 'keyword', 'word2vec'),
    ('Q16', 'typo', 'retreival augmented generaton'),
    ('Q17', 'ambiguous', 'attention'),
    ('Q18', 'out_of_domain_probe', 'medieval pottery'),
]

def request_json(base_url: str, path: str, payload=None, timeout=240):
    request = urllib.request.Request(
        base_url.rstrip('/') + path,
        data=json.dumps(payload).encode('utf-8') if payload is not None else None,
        headers={'Content-Type': 'application/json'},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f'API HTTP {error.code}: {error.read().decode("utf-8", errors="replace")}') from error


def single_line(value):
    return str(value or '').replace('\r', ' ').replace('\n', ' ')


def publication_year(paper, doc_id):
    """Use first arXiv submission year, not last-update year or invented journal year."""
    date = paper.get('submitted_date')
    if date:
        for parse in (parsedate_to_datetime, dt.datetime.fromisoformat):
            try:
                return str(parse(date).year), 'first_arxiv_submission_date'
            except (ValueError, TypeError, IndexError):
                pass
    # arXiv IDs encode initial submission YYMM. Old-style identifiers start in 1991.
    numeric = str(doc_id).rsplit('/', 1)[-1]
    if len(numeric) >= 4 and numeric[:4].isdigit() and 1 <= int(numeric[2:4]) <= 12:
        yy = int(numeric[:2])
        return str(1900 + yy if yy >= 91 else 2000 + yy), 'arxiv_identifier_fallback'
    return 'unknown', 'unavailable'


def snippet(abstract):
    text = single_line(abstract)
    return text[:700] + ('...' if len(text) > 700 else '')


def markdown_text(value):
    return html.escape(single_line(value), quote=False).replace('|', '\\|')


def export_query(query_id, category, query, response, seed, allow_unavailable):
    rankings = response['rankings']
    timings = response['timings']
    metadata = response['papers']
    modes = {}
    for mode in MODES:
        source_key = MODE_MAP[mode]
        if source_key not in rankings:
            if mode != 'rrf_rerank' or not allow_unavailable:
                raise RuntimeError(f'{query_id}: API does not expose {mode}; refusing to invent results.')
            modes[mode] = {
                'status': 'unavailable', 'latency_ms': None, 'returned_count': None,
                'papers': None,
                'note': 'The existing API has no cross-encoder reranking path. Not executed; not a zero-result search.',
            }
            continue
        items = rankings[source_key][:10]
        # Never silently change rankings if an unexpected duplicate appears.
        ids = [str(item['doc_id']) for item in items]
        if len(ids) != len(set(ids)):
            raise RuntimeError(f'{query_id}/{mode}: duplicate arXiv IDs in the API top ten.')
        latency_key = LATENCY_MAP.get(mode)
        if latency_key is None or latency_key not in timings:
            raise RuntimeError(f'{query_id}/{mode}: no documented latency field in this API; adapt to its actual timing contract.')
        latency = float(timings[latency_key])
        if not math.isfinite(latency) or latency < 0:
            raise RuntimeError(f'{query_id}/{mode}: invalid latency')
        papers = []
        for rank, item in enumerate(items, 1):
            score = float(item['score'])
            if not math.isfinite(score):
                raise RuntimeError(f'{query_id}/{mode}: nonfinite score')
            if item['doc_id'] not in metadata:
                raise RuntimeError(f'{query_id}: API omitted metadata for {item["doc_id"]}')
            papers.append({'arxiv_id': str(item['doc_id']), 'rank': rank, 'raw_score': score})
        modes[mode] = {
            'status': 'ok', 'latency_ms': latency, 'latency_source': latency_key,
            'returned_count': len(papers), 'papers': papers,
            'note': f'Returned {len(papers)} of requested 10 results.' if len(papers) < 10 else None,
        }
    pool_ids = sorted({p['arxiv_id'] for mode in modes.values() for p in mode['papers'] or []})
    random.Random(f'{seed}:{query_id}').shuffle(pool_ids)
    labels = {pid: f'P{i}' for i, pid in enumerate(pool_ids, 1)}
    lines = [f'# {query_id} | {category} | {markdown_text(query)}', '', '## Papers (shuffled order, do not sort by rank)', '']
    pool = []
    for pid in pool_ids:
        paper = metadata[pid]
        year, year_source = publication_year(paper, pid)
        abstract = snippet(paper.get('abstract', ''))
        lines.extend([
            f'### {labels[pid]} | arXiv:{pid} | {markdown_text(paper.get("title", pid))} | {year}',
            f'Abstract: {html.escape(abstract, quote=False)}', '',
        ])
        pool.append({'paper': labels[pid], 'arxiv_id': pid, 'publication_year': year, 'year_source': year_source})
    lines.extend(['## Rank table (for metric computation)', '', '| Paper | bm25 | dense | rrf | rrf_rerank |', '|---|---|---|---|---|'])
    rank_maps = {mode: {p['arxiv_id']: p['rank'] for p in result['papers'] or []} for mode, result in modes.items()}
    for pid in pool_ids:
        lines.append('| ' + ' | '.join([labels[pid], *[str(rank_maps[mode].get(pid, '-')) for mode in MODES]]) + ' |')
    # Notes remain outside Papers; '-' in the unavailable column is explicitly qualified.
    lines.extend(['', 'Note: rrf_rerank is unavailable in the current API; its column is not a zero-result run.'] if modes['rrf_rerank']['status'] == 'unavailable' else [])
    for mode, data in modes.items():
        if data['status'] == 'ok' and data['returned_count'] < 10:
            lines.extend(['', f'Note: {mode} returned {data["returned_count"]} of 10 requested results.'])
    record = {
        'category': category, 'query': query, 'pool_size': len(pool), 'pool': pool,
        'modes': modes, 'api_run_id': response.get('id'),
        'effective_configuration': response.get('config'),
        'index_status': response.get('index_status'), 'provenance': response.get('provenance'),
        'shared_comparison_timings_ms': response['timings'],
    }
    return '\n'.join(lines) + '\n', record


def source_hashes():
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [ROOT/'evaluation/backend.py', ROOT/'evaluation/metrics.py']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--api-url', default='http://127.0.0.1:8000')
    parser.add_argument('--output-dir', type=Path, default=ROOT/'reports/evaluation_export')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--allow-unavailable-reranker', action='store_true',
                        help='Explicitly permit the current three-mode API; unavailable reranking is marked, never simulated.')
    args = parser.parse_args()
    before = source_hashes()
    status = request_json(args.api_url, '/api/status')
    if not status.get('ready'):
        raise RuntimeError(f'API is not ready: {status}')
    schema = request_json(args.api_url, '/openapi.json')
    props = schema.get('components', {}).get('schemas', {}).get('SearchInput', {}).get('properties', {})
    if not args.allow_unavailable_reranker:
        raise RuntimeError('The inspected API has no reranker or recency implementation. Use --allow-unavailable-reranker only to export the three existing modes as explicitly marked.')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        'schema_version': 1, 'generated_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        'api_url': args.api_url, 'random_seed': args.seed,
        'shuffle_rule': 'Sort arXiv IDs, then shuffle with random.Random(f"{seed}:{query_id}") before assigning P labels.',
        'requested_top_k': 10,
        'execution': 'One existing POST /api/search comparison per query; no retrieval or scoring is reimplemented.',
        'latency_semantics': {
            'bm25': 'API bm25_ms: tokenization and sparse retrieval.',
            'dense': 'API dense_total_ms: query encoding plus Qdrant retrieval.',
            'rrf': 'API hybrid_pipeline_ms: sequential keyword and dense branches plus existing RRF fusion.',
            'rrf_rerank': 'Unavailable; latency is null, not zero.',
            'caveat': 'Branches share one comparison execution. These are API component timings, not independent mode endpoint wall times.',
        },
        'recency_ranking': {'status': 'not_implemented', 'note': 'rrf preserves the current plain-RRF API default; no recency adjustment is added.'},
        'publication_year_definition': 'Initial arXiv submission year; not necessarily journal publication year. Each pool entry records its source.',
        'categories': 'Descriptive query categories assigned by the exporter, not relevance labels. out_of_domain_probe does not assume no relevant papers exist.',
        'api_search_defaults': {key: value.get('default') for key, value in props.items() if 'default' in value},
        'retrieval_source_sha256_before': before, 'queries': {},
    }
    paths = []
    for query_id, category, query in QUERIES:
        start = time.perf_counter()
        # Only top_k changes the number displayed/exported. All ranking controls
        # and candidate-depth parameters are deliberately left to API defaults.
        response = request_json(args.api_url, '/api/search', {'query': query, 'top_k': 10})
        wall_ms = (time.perf_counter() - start) * 1000
        markdown, record = export_query(query_id, category, query, response, args.seed, args.allow_unavailable_reranker)
        path = args.output_dir / f'eval_{query_id}.md'
        path.write_text(markdown, encoding='utf-8')
        record.update(api_request_wall_ms=wall_ms, markdown_path=str(path.resolve()))
        summary['queries'][query_id] = record
        paths.append(path)
        # Persist partial progress if another query later fails unexpectedly.
        (args.output_dir/'eval_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
        print(f'{query_id}: pool_size={record["pool_size"]} | {path.resolve()}', flush=True)
    after = source_hashes()
    if before != after:
        raise RuntimeError('Retrieval source files changed during export; investigate before comparing results.')
    summary.update(retrieval_source_sha256_after=after, retrieval_source_unchanged=True,
                   final_index_status=request_json(args.api_url, '/api/status'), status='complete_with_unavailable_reranker')
    summary_path = args.output_dir/'eval_summary.json'
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    print(f'Summary: {summary_path.resolve()}', flush=True)
    print('Recency: not implemented in existing API. Reranker: unavailable; no results or scores fabricated.', flush=True)


if __name__ == '__main__':
    main()
