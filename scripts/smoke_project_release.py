"""Run local end-to-end checks against the prepared search corpus."""
from datetime import datetime, timezone
import sys
import json
from pathlib import Path
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.search_options import submission_time
BASE = 'http://127.0.0.1:8000'


def request(path, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(BASE + path, data=data,
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=60) as response:
        return json.load(response)


def lookup(query, **settings):
    return request('/api/lookup?' + urllib.parse.urlencode({'query': query, **settings}))


def main():
    checks = {}
    status = request('/api/status?dense_model=qwen3')
    assert status['ready'] and status['canonical_documents'] == status['points_count'] == 3_215_242
    checks['corpus'] = status['points_count']
    title = lookup('Attention Is All You Need', mode='title')
    assert any(row['doc_id'] == '1706.03762' for row in title['title_matches'])
    checks['title'] = '1706.03762'
    author = lookup('Ashish Vaswani', mode='author', limit=5)
    assert author['author_matches']
    checks['author'] = len(author['author_matches'])
    assert not lookup('no such research title qzyxtjk 98231', mode='title')['title_matches']
    checks['empty_lookup'] = True
    for model in ('qwen3', 'specter2'):
        result = request('/api/search', {'query': 'parameter-efficient fine-tuning',
                                         'dense_model': model, 'top_k': 5,
                                         'categories': ['cs.CL'], 'year_min': 2020,
                                         'sort': 'newest'})
        for name in ('bm25', 'dense', 'hybrid'):
            papers = [result['papers'][row['doc_id']] for row in result['rankings'][name][:5]]
            assert len(papers) == 5 and all('cs.CL' in p['categories'] for p in papers)
            dates = [submission_time(p['submitted_date']) for p in papers]
            assert dates == sorted(dates, reverse=True)
            assert all(datetime.fromtimestamp(d, timezone.utc).year >= 2020 for d in dates)
        checks[model] = result['id']
    try:
        request('/api/search', {'query': 'test', 'rerank': True})
    except urllib.error.HTTPError as error:
        assert error.code == 422
    else:
        raise AssertionError('Live reranking should be rejected.')
    checks['rerank_rejected'] = True
    (ROOT / 'reports/project_release_smoke.json').write_text(json.dumps(checks, indent=2) + '\n')
    print(json.dumps(checks, indent=2))


if __name__ == '__main__':
    main()
