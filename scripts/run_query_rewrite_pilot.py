"""Collect an offline query-side comparison using the unchanged API and existing RRF.

The optional reranker is experimental and never installed into the live search path.
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import random
import sqlite3
import sys
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.export_evaluation_pool import request_json,source_hashes,markdown_text
from scripts.evaluate_niche import write_json
from evaluation.metrics import fuse

DEFAULT=ROOT/'reports/query_rewrite_pilot'
DEFINITION=ROOT/'evaluation/query_rewrite_pilot/queries.json'
MODEL='cross-encoder/ms-marco-TinyBERT-L2-v2'


def metadata(ids):
    con=sqlite3.connect(f'file:{ROOT/"datasets/papers.sqlite3"}?mode=ro',uri=True);con.row_factory=sqlite3.Row
    try:
        result={}
        ids=list(ids)
        for offset in range(0,len(ids),200):
            batch=ids[offset:offset+200]
            for r in con.execute('SELECT doc_id,title,abstract,submitted_date FROM papers WHERE doc_id IN ('+','.join('?' for _ in batch)+')',batch):result[r['doc_id']]=dict(r)
        if set(ids)!=set(result):raise ValueError('Missing paper metadata')
        return result
    finally:con.close()


def build_comparison(raw,rewritten):
    for key in ('candidates','rrf_k','bm25_weight','dense_weight','hnsw_ef','exact'):
        if raw['config'][key]!=rewritten['config'][key]:raise ValueError('Retrieval configurations differ')
    config=raw['config']
    return {
        'bm25':raw['rankings']['bm25'],
        'dense':raw['rankings']['dense'],
        'hybrid':raw['rankings']['hybrid'],
        'rewrite_bm25':rewritten['rankings']['bm25'],
        'rewrite_dense':rewritten['rankings']['dense'],
        'rewrite_hybrid':fuse(raw['rankings']['bm25'],rewritten['rankings']['dense'],config['rrf_k'],config['bm25_weight'],config['dense_weight']),
    }


def coverages(definition,methods):
    output={}
    for topic in definition['topics']:
        seeds={p['arxiv_id'] for p in topic['anchors']}
        output[topic['id']]={}
        for name,items in methods[topic['id']].items():
            ranks={p['doc_id']:i for i,p in enumerate(items,1)}
            output[topic['id']][name]={'seed_ranks':{pid:ranks.get(pid) for pid in sorted(seeds)},
                'known_positive_recall_at_100':len(seeds & {p['doc_id'] for p in items[:100]})/len(seeds),
                'at_least_one_known_positive_at_100':bool(seeds & {p['doc_id'] for p in items[:100]}),
                'known_positive_mrr_at_10':next((1/i for i,p in enumerate(items[:10],1) if p['doc_id'] in seeds),0),
                'known_positive_hit_at_10':bool(seeds & {p['doc_id'] for p in items[:10]}),
                'candidate_count':min(100,len(items))}
    return output


def collect(args):
    base=args.output;base.mkdir(parents=True,exist_ok=True)
    frozen=base/'queries.frozen.json';blob=DEFINITION.read_bytes()
    if frozen.exists() and frozen.read_bytes()!=blob:raise ValueError('Definitions changed; use new output directory')
    frozen.write_bytes(blob);definition=json.loads(blob)
    before=source_hashes();runs=base/'runs';runs.mkdir(exist_ok=True)
    tasks=[(t,v) for t in definition['topics'] for v in ('original','reformulated')]
    random.Random(definition['seed']).shuffle(tasks)
    for topic,variant in tasks:
        path=runs/(topic['id']+'-'+variant+'.json')
        if not path.exists():
            r=request_json(args.api_url,'/api/search',{'query':topic[variant+'_query'],'intent':'; '.join(topic['required_facets']),'top_k':10})
            write_json(path,r)
        print(topic['id'],variant,'collected',flush=True)
    methods={}
    for topic in definition['topics']:
        raw=json.loads((runs/(topic['id']+'-original.json')).read_text())
        rewritten=json.loads((runs/(topic['id']+'-reformulated.json')).read_text())
        methods[topic['id']]=build_comparison(raw,rewritten)
    write_json(base/'rankings.json',methods)
    coverage=coverages(definition,methods);write_json(base/'candidate_coverage.json',coverage)
    successful=sum(row['rewrite_hybrid']['at_least_one_known_positive_at_100'] for row in coverage.values())
    assert source_hashes()==before
    write_json(base/'manifest.json',dict(status='collected',created_at=dt.datetime.now(dt.timezone.utc).isoformat(),definition_sha256=hashlib.sha256(blob).hexdigest(),retrieval_sources=before,retrieval_sources_unchanged=True,api_url=args.api_url,api_requests=len(tasks),reformulation='Fixed hand-authored diagnostic, not a deployed rewriting service.',rerank_gate=dict(minimum_queries_with_seed_in_top100=6,actual=successful,passed=successful>=6),alternate_encoder_gate=dict(missing_seed_queries=8-successful,triggered=8-successful>=3),independent_human_validation=False))
    print('Rerank gate:',successful,'/8 queries have a known positive in rewritten hybrid top100',flush=True)


def rerank(args):
    base=args.output;manifest=json.loads((base/'manifest.json').read_text())
    if not manifest['rerank_gate']['passed']:raise ValueError('Predefined candidate-coverage gate did not pass; no reranker trial.')
    import torch
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    torch.set_num_threads(4)
    start=time.perf_counter();tokenizer=AutoTokenizer.from_pretrained(MODEL)
    model=AutoModelForSequenceClassification.from_pretrained(MODEL,use_safetensors=True).eval()
    if model.config.num_labels != 1:
        raise ValueError('This pilot expects a single relevance logit per query-paper pair.')
    load_ms=(time.perf_counter()-start)*1000
    definition=json.loads((base/'queries.frozen.json').read_text());methods=json.loads((base/'rankings.json').read_text());samples=[]
    out={tid:dict(values) for tid,values in methods.items()}
    for topic in definition['topics']:
        candidates=methods[topic['id']]['rewrite_hybrid'][:100]
        ids=[p['doc_id'] for p in candidates];papers=metadata(ids)
        passages=[papers[pid]['title']+' [SEP] '+papers[pid]['abstract'] for pid in ids]
        scores=[];start=time.perf_counter()
        for offset in range(0,len(ids),16):
            batch=passages[offset:offset+16]
            inputs=tokenizer([topic['original_query']]*len(batch),batch,padding=True,truncation='only_second',max_length=512,return_tensors='pt')
            with torch.inference_mode():scores.extend(model(**inputs).logits[:,0].tolist())
        elapsed=(time.perf_counter()-start)*1000
        ranked=sorted([{'doc_id':pid,'score':float(score)} for pid,score in zip(ids,scores,strict=True)],key=lambda r:(-r['score'],r['doc_id']))
        assert set(ids)=={p['doc_id'] for p in ranked}
        out[topic['id']]['rerank']=ranked
        samples.append(dict(query_id=topic['id'],candidates=len(ids),rerank_ms=elapsed))
        print(topic['id'],'reranked',len(ids),'in',round(elapsed,1),'ms',flush=True)
        write_json(base/'reranked_rankings.json',out)
    write_json(base/'reranker.json',dict(model=MODEL,model_revision=getattr(model.config,'_commit_hash',None),training_domain='MS MARCO passages, not scientific abstracts',device='CPU',threads=4,max_length=512,batch_size=16,query_input='Original question, not reformulation',candidates='Rewritten hybrid top100; no known positives injected',load_ms=load_ms,samples=samples,service_changed=False))
    write_json(base/'candidate_coverage_reranked.json',coverages(definition,out))
    assert source_hashes()==manifest['retrieval_sources']


def pool(args):
    base=args.output;definition=json.loads((base/'queries.frozen.json').read_text())
    path=base/'reranked_rankings.json'
    methods=json.loads((path if path.exists() else base/'rankings.json').read_text())
    directory=base/'judging';directory.mkdir(exist_ok=True);rows=[];pools={}
    for topic in definition['topics']:
        ids=sorted({p['doc_id'] for items in methods[topic['id']].values() for p in items[:5]}|{p['arxiv_id'] for p in topic['anchors']})
        random.Random(str(definition['seed'])+topic['id']).shuffle(ids)
        pools[topic['id']]=ids;papers=metadata(ids)
        lines=['# '+topic['id']+' | '+topic['name'],'','Original question: '+topic['original_query'],'','Required facets:',*['- '+f for f in topic['required_facets']],'','Grades: 0 unrelated; 1 background or misses a required facet; 2 useful with minor limitation; 3 direct. Paper order is shuffled; ranks and methods omitted.','']
        for i,pid in enumerate(ids,1):
            paper=papers[pid]
            lines+=['### P'+str(i)+' | arXiv:'+pid+' | '+markdown_text(paper['title']),'',markdown_text(paper['abstract']),'']
            rows.append(dict(query_id=topic['id'],arxiv_id=pid,grade='',reason='',assessor='',evidence_url='https://arxiv.org/abs/'+pid))
        (directory/(topic['id']+'.md')).write_text('\n'.join(lines)+'\n')
        print(topic['id'],'pool',len(ids),flush=True)
    write_json(base/'pool.json',pools)
    # Refuse to silently replace a judged pool.
    qrels=base/'judgments.csv'
    if qrels.exists():
        existing=list(csv.DictReader(qrels.open()))
        if {(r['query_id'],r['arxiv_id']) for r in existing}!={(r['query_id'],r['arxiv_id']) for r in rows}:raise ValueError('Pool changed; preserve existing qrels and assess a new version.')
    else:
        with qrels.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('Pooled top-five judgments required:',len(rows),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['collect','rerank','pool'])
    p.add_argument('--output',type=Path,default=DEFAULT);p.add_argument('--api-url',default='http://127.0.0.1:8000')
    args=p.parse_args();globals()[args.action](args)
if __name__=='__main__':main()
