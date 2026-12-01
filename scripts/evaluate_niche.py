"""Freeze, collect and score a topic-paired benchmark through the existing API."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import random
import sqlite3
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.export_evaluation_pool import request_json, source_hashes, markdown_text
from evaluation.metrics import evaluate

MODES = {'bm25': 'bm25', 'dense': 'dense', 'rrf': 'hybrid'}
TIMINGS = {'bm25': 'bm25_ms', 'dense': 'dense_total_ms', 'rrf': 'hybrid_pipeline_ms'}
DEFAULT = ROOT/'reports/niche_v1'
TOPICS = ROOT/'evaluation/niche_v1/topics.json'


def write_json(path, value):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    temporary.replace(path)


def metadata_for(ids):
    con = sqlite3.connect(f'file:{ROOT / "datasets/papers.sqlite3"}?mode=ro', uri=True)
    con.row_factory = sqlite3.Row
    try:
        records = {}
        for offset in range(0, len(ids), 200):
            part = ids[offset:offset+200]
            for row in con.execute('SELECT doc_id,title,abstract,submitted_date FROM papers WHERE doc_id IN ('+','.join('?' for _ in part)+')', part):
                records[row['doc_id']] = dict(row)
        return records
    finally:
        con.close()


def collect(args):
    args.output.mkdir(parents=True, exist_ok=True)
    data = json.loads(args.topics.read_text())
    digest = hashlib.sha256(args.topics.read_bytes()).hexdigest()
    frozen = args.output/'topics.frozen.json'
    if frozen.exists() and hashlib.sha256(frozen.read_bytes()).hexdigest() != digest:
        raise ValueError('Frozen topics differ. Use a new output directory instead of modifying a running benchmark.')
    frozen.write_bytes(args.topics.read_bytes())
    manifest_path = args.output/'manifest.json'
    before = source_hashes()
    configuration = {'top_k': data['pool_depth']}  # all scoring controls remain API defaults
    status = request_json(args.api_url, '/api/status')
    if not status.get('ready'):
        raise ValueError(f'API not ready: {status}')
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous['retrieval_sources'] != before or previous['exact_diagnostic'] != args.exact:
            raise ValueError('Source or diagnostic settings changed; choose a new output directory.')
    else:
        previous = {'version': data['version'], 'topic_sha256': digest,
                    'retrieval_sources': before, 'initial_status': status, 'api_url': args.api_url,
                    'exact_diagnostic': args.exact, 'request_overrides': configuration,
                    'reranker': 'unavailable', 'recency': 'not implemented by existing engine',
                    'judgments': 'Blank; no automatic relevance labels are created.',
                    'latency': 'One shared-branch API measurement per query; descriptive, not a latency benchmark.',
                    'order': 'Seeded shuffle of topics/variants; cached results reused on resume.'}
        write_json(manifest_path, previous)
    runs_dir = args.output/'runs'
    runs_dir.mkdir(exist_ok=True)
    queries = [(topic, query) for topic in data['topics'] for query in topic['queries']]
    random.Random(data['seed']).shuffle(queries)
    effective = None
    for topic, query in queries:
        for diagnostic in ([False, True] if args.exact else [False]):
            suffix = '.exact' if diagnostic else ''
            path = runs_dir/(query['id']+suffix+'.json')
            if not path.exists():
                payload = dict(configuration, query=query['text'], intent=topic['intent'])
                if diagnostic:
                    payload['exact'] = True
                response = request_json(args.api_url, '/api/search', payload)
                write_json(path, response)
            else:
                response = json.loads(path.read_text())
            config = dict(response['config'])
            config.pop('exact')
            if effective is not None and config != effective:
                raise ValueError('Effective API defaults changed across queries; do not aggregate this run.')
            effective = config
            print(f'{query["id"]}{suffix}: collected', flush=True)
    qrels = args.output/'judgments.csv'
    rows = []
    inventory = {}
    judge_dir = args.output/'judging'
    judge_dir.mkdir(exist_ok=True)
    for topic in data['topics']:
        ids = set()
        for query in topic['queries']:
            for suffix in (['', '.exact'] if args.exact else ['']):
                response = json.loads((runs_dir/(query['id']+suffix+'.json')).read_text())
                for key in MODES.values():
                    ids.update(item['doc_id'] for item in response['rankings'][key][:data['pool_depth']])
        # Independent, preselected anchors enter the pool even if no method finds them.
        ids.update(p['arxiv_id'] for p in topic['seed_papers'])
        papers = metadata_for(sorted(ids))
        absent = ids-set(papers)
        if absent:
            raise ValueError(f'Corpus lacks pooled/anchor metadata: {sorted(absent)}')
        ids = sorted(ids)
        random.Random(f'{data["seed"]}:{topic["id"]}').shuffle(ids)
        inventory[topic['id']] = ids
        lines = [f'# {topic["id"]}: {topic["name"]}', '', '## Research need', '', topic['intent'], '',
                 'Grade against this shared need for all three equivalent query formulations.', '',
                 'Required facets:', *['- '+f for f in topic['required_facets']], '',
                 'Nearby subjects that do not by themselves satisfy the need:', *['- '+f for f in topic['near_misses']], '',
                 'Grades: 3 = directly addresses all facets; 2 = substantively addresses the need with a minor limitation; '
                 '1 = background or misses a required facet; 0 = unrelated. Use the full paper when the abstract is insufficient. '
                 'Leave uncertain cases blank until checked. Record a reason and assessor in judgments.csv.', '',
                 '## Papers in fixed shuffled order', '']
        for i, pid in enumerate(ids, 1):
            paper = papers[pid]
            lines.extend([f'### P{i} | arXiv:{pid} | {markdown_text(paper["title"])}', '',
                          markdown_text(paper['abstract']), '', f'[Full paper](https://arxiv.org/abs/{pid})', ''])
            rows.append({'topic_id': topic['id'], 'arxiv_id': pid, 'grade': '', 'reason': '', 'assessor': '', 'evidence_url': ''})
        (judge_dir/(topic['id']+'.md')).write_text('\n'.join(lines)+'\n')
        print(f'{topic["id"]}: {len(ids)} papers | {judge_dir/(topic["id"]+".md")}', flush=True)
    write_json(args.output/'pool.json', inventory)
    if not qrels.exists():
        with qrels.open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    after = source_hashes()
    if before != after:
        raise ValueError('Retrieval sources changed during collection.')
    previous.update(status='collected_awaiting_judgments', effective_configuration=effective,
                    final_status=request_json(args.api_url, '/api/status'), retrieval_sources_unchanged=True,
                    query_count=len(queries), judgments_required=len(rows), pool_sizes={k: len(v) for k,v in inventory.items()})
    write_json(manifest_path, previous)
    print(f'Judgments: {qrels}\nManifest: {manifest_path}')


def read_judgments(path, pool):
    result = {tid: {} for tid in pool}
    seen = set()
    with path.open(newline='') as file:
        for row in csv.DictReader(file):
            key = (row['topic_id'], row['arxiv_id'])
            if key in seen:
                raise ValueError(f'Duplicate judgment: {key}')
            seen.add(key)
            if key[0] not in pool or key[1] not in pool[key[0]]:
                raise ValueError(f'Judgment outside frozen pool: {key}')
            if not row['grade'].strip():
                continue
            if row['grade'] not in ('0', '1', '2', '3'):
                raise ValueError(f'Invalid grade: {key}')
            if not row['reason'].strip() or not row['assessor'].strip():
                raise ValueError(f'Graded rows require a reason and assessor: {key}')
            result[key[0]][key[1]] = int(row['grade'])
    return result


def paired_interval(deltas, seed=42):
    rng = random.Random(seed)
    samples = sorted(statistics.mean(rng.choices(deltas, k=len(deltas))) for _ in range(5000))
    return {'mean_delta': statistics.mean(deltas), 'ci95_topic_bootstrap': [samples[125], samples[4874]],
            'wins': sum(d>1e-12 for d in deltas), 'ties': sum(abs(d)<=1e-12 for d in deltas),
            'losses': sum(d < -1e-12 for d in deltas), 'topics': len(deltas)}


def score(args):
    data = json.loads((args.output/'topics.frozen.json').read_text())
    pool = json.loads((args.output/'pool.json').read_text())
    judgments = read_judgments(args.output/'judgments.csv', pool)
    missing = sum(len(ids)-len(judgments[tid]) for tid, ids in pool.items())
    if missing:
        raise ValueError(f'{missing} pooled papers remain unjudged. Refusing to score missing labels as irrelevant.')
    metrics = []
    for topic in data['topics']:
        labels = judgments[topic['id']]
        for query in topic['queries']:
            run = json.loads((args.output/'runs'/(query['id']+'.json')).read_text())
            for mode, key in MODES.items():
                ids = [item['doc_id'] for item in run['rankings'][key]]
                for k in (5, 10):
                    values = evaluate(ids, ids, labels, k=k)
                    # Candidate judgments exist only for the frozen shallow pool.
                    values.pop('candidate_pooled_recall', None)
                    seeds = {p['arxiv_id'] for p in topic['seed_papers']}
                    values['anchor_hit_at_k'] = int(bool(seeds & set(ids[:k])))
                    metrics.append(dict(topic=topic['id'], split=topic['split'], variant=query['variant'],
                                        query_id=query['id'], mode=mode, k=k,
                                        latency_ms=run['timings'][TIMINGS[mode]], **values))
    aggregates = []
    comparisons = []
    fields = ('precision_at_k', 'ndcg_at_k', 'mrr_at_k', 'pooled_recall_at_k', 'anchor_hit_at_k')
    variants = list(dict.fromkeys(q['variant'] for t in data['topics'] for q in t['queries']))
    reference_variant = data.get('reference_variant', 'technical')
    for split in ('all', 'development', 'test'):
        for variant in variants:
            for k in (5, 10):
                subset = [r for r in metrics if r['variant']==variant and r['k']==k and (split=='all' or r['split']==split)]
                for mode in MODES:
                    selected = [r for r in subset if r['mode']==mode]
                    aggregates.append(dict(split=split, variant=variant, k=k, mode=mode,
                        queries=len(selected), **{f: statistics.mean(r[f] for r in selected if r[f] is not None)
                        if any(r[f] is not None for r in selected) else None for f in fields}))
                for mode in ('dense', 'rrf'):
                    for field in ('ndcg_at_k', 'precision_at_k'):
                        base = {r['topic']:r[field] for r in subset if r['mode']=='bm25'}
                        deltas = [r[field]-base[r['topic']] for r in subset if r['mode']==mode and r[field] is not None and base[r['topic']] is not None]
                        if deltas:
                            comparisons.append(dict(split=split,variant=variant,k=k,comparison=f'{mode}-bm25',metric=field,**paired_interval(deltas)))
    # Compare formulations within each topic; paraphrases are paired observations.
    phrasing = []
    for split in ('all', 'development', 'test'):
        for mode in MODES:
            for variant in (v for v in variants if v != reference_variant):
                selected = [r for r in metrics if r['mode']==mode and r['k']==10 and (split=='all' or r['split']==split)]
                base = {r['topic']:r['ndcg_at_k'] for r in selected if r['variant']==reference_variant}
                deltas = [r['ndcg_at_k']-base[r['topic']] for r in selected if r['variant']==variant and r['ndcg_at_k'] is not None and base[r['topic']] is not None]
                if deltas:
                    phrasing.append(dict(split=split,mode=mode,comparison=variant+'-'+reference_variant,metric='ndcg_at_10',**paired_interval(deltas)))
    exact_diagnostics = []
    for topic in data['topics']:
        for query in topic['queries']:
            path = args.output/'runs'/(query['id']+'.exact.json')
            if not path.exists():
                continue
            ann = json.loads((args.output/'runs'/(query['id']+'.json')).read_text())
            exact = json.loads(path.read_text())
            a = [p['doc_id'] for p in ann['rankings']['dense'][:10]]
            b = [p['doc_id'] for p in exact['rankings']['dense'][:10]]
            exact_diagnostics.append(dict(query_id=query['id'],ann_overlap_with_exact_top10=len(set(a)&set(b))/len(b) if b else None,
                ann_ndcg_at_10=evaluate(a,a,judgments[topic['id']],k=10)['ndcg_at_k'],
                exact_ndcg_at_10=evaluate(b,b,judgments[topic['id']],k=10)['ndcg_at_k']))
    result = {'status': 'fully_judged', 'phrasing_changes': phrasing, 'exact_diagnostics': exact_diagnostics, 'per_query': metrics, 'aggregates': aggregates, 'paired_comparisons': comparisons,
              'notes': ['All pool labels required; no missing grades treated as irrelevant.',
                        'Recall and nDCG ideals use a pooled relevance set, not exhaustive corpus judgments.',
                        'Bootstrap units are topics within a variant, never 36 independent paraphrases.',
                        'Test topics are an author-designed holdout, not independently authored external validation.',
                        'Anchor hit is known-paper discovery only, not relevance precision.',
                        'Latency is a single shared-branch observation; do not interpret as production performance.']}
    provenance_path = args.output/'assessment/provenance.json'
    if provenance_path.exists():
        result['judgment_provenance'] = json.loads(provenance_path.read_text())
        result['notes'].insert(0, 'Relevance labels are provisional automated single-assessor judgments; no independent human validation.')
    write_json(args.output/'metrics.json', result)
    lines = ['# Niche retrieval evaluation', '', 'All frozen pool entries have labels. Primary metric: nDCG@10, reported separately by query formulation.', '',
             '| Split | Variant | Mode | Topics | nDCG@10 | P@10 | MRR@10 |', '|---|---|---|---|---|---|---|']
    if provenance_path.exists():
        lines[2] += ' Labels are provisional automated judgments, without independent human validation.'
    for row in aggregates:
        if row['k']==10:
            fmt=lambda v: f'{v:.3f}' if v is not None else 'N/A'
            lines.append('| '+' | '.join([row['split'],row['variant'],row['mode'],str(row['queries']),*[fmt(row[f]) for f in ('ndcg_at_k','precision_at_k','mrr_at_k')]])+' |')
    lines.extend(['', *['- '+note for note in result['notes']], '', 'Paired topic bootstrap intervals, per-query metrics and anchor diagnostics: metrics.json.'])
    (args.output/'report.md').write_text('\n'.join(lines)+'\n')
    print(args.output/'metrics.json')
    print(args.output/'report.md')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('collect', 'score'))
    parser.add_argument('--output', type=Path, default=DEFAULT)
    parser.add_argument('--topics', type=Path, default=TOPICS)
    parser.add_argument('--api-url', default='http://127.0.0.1:8000')
    parser.add_argument('--exact', action='store_true', help='Additionally pool exact Qdrant API results. Use a separate output directory.')
    args = parser.parse_args()
    if args.action=='collect': collect(args)
    else: score(args)


if __name__=='__main__':
    main()
