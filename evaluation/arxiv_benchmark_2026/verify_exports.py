"""Independent, read-only evidence/ZIP checks; never judges paper relevance."""
from pathlib import Path
import csv,hashlib,json,random,re,sqlite3,zipfile
OUT=Path(__file__).resolve().parent
MODES=['bm25','specter','qwen','hybrid_specter','hybrid_qwen']
MAPPING={'bm25':('qwen3','bm25'),'specter':('specter2','dense'),'qwen':('qwen3','dense'),'hybrid_specter':('specter2','hybrid'),'hybrid_qwen':('qwen3','hybrid')}
def load(p):return json.loads(p.read_text())
def lines(p):return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    instruction=load(OUT/'manifest.json');queries=load(OUT/'queries.json')
    original=dict(re.findall(r'^`(G\d{2}[EN])`: "([^\n]+)"$',(OUT/'task_instructions.md').read_text(),re.M))
    assert len(queries)==24 and {q['query_id']:q['query_text'] for q in queries}==original
    results=lines(OUT/'results.jsonl');papers=lines(OUT/'papers.jsonl')
    assert len(results)==120 and {(r['query_id'],r['mode']) for r in results}=={(qid,mode) for qid in original for mode in MODES}
    keyed={(r['query_id'],r['mode']):r for r in results};by_paper={};global_meta={}
    calls={p.stem:load(p) for p in (OUT/'raw_calls').glob('*.json')};measured=[c for c in calls.values() if c['kind']=='measured']
    assert len(measured)==144
    for c in measured:
        assert set(c['request'])=={'query','dense_model','top_k'}
        qid=c['call_id'].split('-')[0];assert c['request']['query']==original[qid] and c['request']['top_k']==20
        if c['status']=='ok':
            assert c['response']['query']==original[qid]
            assert 'judgments' not in c['response'] and 'metrics' not in c['response']
    for p in papers:
        key=p['query_id'],p['arxiv_id'];assert key not in by_paper;by_paper[key]=p
        d={k:v for k,v in p.items() if k!='query_id'}
        if p['arxiv_id'] in global_meta:assert global_meta[p['arxiv_id']]==d
        global_meta[p['arxiv_id']]=d
    for r in results:
        assert r['returned_count']==len(r['results'])
        assert [x['rank'] for x in r['results']]==list(range(1,r['returned_count']+1))
        assert len({x['arxiv_id'] for x in r['results']})==r['returned_count']
        if r['status']!='ok':continue
        c=calls[r['source_api_call_id']];model,branch=MAPPING[r['mode']]
        candidates=[calls[f'{r["query_id"]}-{model}-r{i}'] for i in (1,2,3)]
        good=[a for a in candidates if a['status']=='ok']
        if not good and r['mode']=='bm25':good=[calls[f'{r["query_id"]}-specter2-r{i}'] for i in (1,2,3) if calls[f'{r["query_id"]}-specter2-r{i}']['status']=='ok']
        assert c['call_id']==good[0]['call_id'],'Primary result was not first successful measurement'
        source=c['response']['rankings'][branch][:20]
        assert r['results']==[{'rank':i,'arxiv_id':re.sub(r'v\d+$','',x['doc_id']),'raw_score':x.get('score')} for i,x in enumerate(source,1)]
        assert r['wall_latency_ms']==c['wall_latency_ms'] and r['standalone_mode_wall_latency_ms'] is None
        for x in source:
            pid=re.sub(r'v\d+$','',x['doc_id']);a=c['response']['papers'][x['doc_id']];p=by_paper[r['query_id'],pid]
            assert p['title']==a['title'] and p['abstract_full']==a['abstract']
            assert p['published_date']==a['submitted_date'] and p['updated_date']==a['update_date'] and p['categories']==a['categories']
    config=load(OUT/'configuration/benchmark_config.json')
    for qid,text in original.items():
        union={x['arxiv_id'] for mode in MODES for x in keyed[qid,mode]['results']}
        assert union=={pid for query,pid in by_paper if query==qid},'Injected/omitted pool paper'
        ids=sorted(union);random.Random(f'42:{qid}').shuffle(ids)
        mapping=load(OUT/'blind_id_maps'/f'{qid}.json');assert mapping=={pid:f'P{i}' for i,pid in enumerate(ids,1)}
        expected=[f'# {qid} | {text}','','## Evaluation criterion',config['criteria'][qid[:3]],'','## Papers (shuffled)','']
        for pid in ids:
            a=by_paper[qid,pid];title=a['title'].replace('\n',' ') if a['title'] is not None else '[Title missing]'
            expected.extend([f'### {mapping[pid]} | arXiv:{pid} | {title}','Abstract:',a['abstract_full'] if a['abstract_full'] is not None else '[Abstract missing]',''])
        assert (OUT/'blind_pools'/f'blind_{qid}.md').read_text()=='\n'.join(expected),'Blind file contains additions/changes'
        with (OUT/'rank_tables'/f'ranks_{qid}.csv').open() as f:rows=list(csv.DictReader(f))
        assert len(rows)==len(union)
        for row in rows:
            pid=row['arXiv ID'];assert row['Paper']==mapping[pid]
            for mode in MODES:
                rank=next((x['rank'] for x in keyed[qid,mode]['results'] if x['arxiv_id']==pid),'-');assert row[mode]==str(rank)
    with (OUT/'latencies.csv').open() as f:timings=list(csv.DictReader(f))
    assert len(timings)==360
    for row in timings:
        c=calls[row['source_api_call_id']];assert float(row['wall_latency_ms'])==c['wall_latency_ms']
    with (OUT/'anchor_checks.csv').open() as f:anchors=list(csv.DictReader(f))
    assert len(anchors)==24
    for row in anchors:
        qid=row['query_id'];pid=row['anchor_arxiv_id']
        for mode in MODES:
            rank=next((x['rank'] for x in keyed[qid,mode]['results'] if x['arxiv_id']==pid),'-')
            if row['indexed']=='True':assert row[mode+'_rank']==str(rank)
    root=next((p for p in OUT.parents if (p/'datasets/papers.sqlite3').exists()),None)
    if root:
        with sqlite3.connect(f'file:{root/"datasets/papers.sqlite3"}?mode=ro',uri=True) as db:
            for pid,a in global_meta.items():
                row=db.execute('SELECT title,abstract FROM papers WHERE doc_id=?',(pid,)).fetchone();assert row and row[0]==a['title'] and row[1]==a['abstract_full']
        for path,value in instruction['source_hashes'].items():assert digest(root/path)==value
    archive=OUT/'arxiv_hybrid_benchmark_2026.zip'
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        expected=set(load(OUT/'export_inventory.json')['files_in_archive']);prefix=OUT.name+'/'
        assert expected=={str(p.relative_to(OUT)) for p in OUT.rglob('*') if p.is_file() and p!=archive},'Directory files omitted from archive inventory'
        assert set(z.namelist())=={prefix+p for p in expected}
        for s in (OUT/'checksums.sha256').read_text().splitlines():
            checksum,path=s.split('  ',1)
            assert digest(OUT/path)==checksum
            assert hashlib.sha256(z.read(prefix+path)).hexdigest()==checksum
        assert z.read(prefix+'checksums.sha256')==(OUT/'checksums.sha256').read_bytes()
    with zipfile.ZipFile(OUT/'blind_pools_only.zip') as z:
        assert set(z.namelist())=={f'blind_pools/blind_{qid}.md' for qid in original}
        for qid in original:assert z.read(f'blind_pools/blind_{qid}.md')==(OUT/'blind_pools'/f'blind_{qid}.md').read_bytes()
    print(f'PASS:24 unchanged queries;120 primary records;144 measured requests;360 timing rows;{len(papers)} query-paper pairs; complete abstracts; blind mappings; anchors; current source hashes; all ZIP checksums.')

if __name__=='__main__':main()
