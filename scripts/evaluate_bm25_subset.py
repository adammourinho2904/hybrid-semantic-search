"""Evaluate only the existing API's BM25 branch on frozen dense-comparison queries."""
from pathlib import Path
import json,sys,statistics,random,csv,datetime,hashlib
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.export_evaluation_pool import request_json
from scripts.compare_dense_models import hashes
from evaluation.metrics import evaluate
OUT=ROOT/'reports/bm25_subset_v1'
DENSE=ROOT/'reports/dense_comparison_v1'
def dump(path,value):path.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')
def load(path):return json.loads(path.read_text())

def collect():
    OUT.mkdir(parents=True,exist_ok=True)
    queries=load(DENSE/'queries.json');dump(OUT/'queries.json',queries)
    before=hashes();prior_dense=load(DENSE/'judgments.json')
    prior_all=load(ROOT/'reports/natural_queries_v1/judgments.json')
    judgments={}
    for q in queries:
        qid=q['id'];target=OUT/f'{qid}_bm25.json'
        if target.exists():r=load(target)
        else:
            payload={'query':q['query'],'intent':q['criterion'],'corpus':'ml_2012_plus','dense_model':'qwen3','top_k':10,'candidates':100,'hnsw_ef':128,'exact':False}
            response=request_json('http://127.0.0.1:8000','/api/search',payload)
            assert response['retrieval_corpus']['documents']==646042
            ranking=response['rankings']['bm25'];timings=[response['timings']]
            for _ in range(2):
                again=request_json('http://127.0.0.1:8000','/api/search',payload)
                assert again['rankings']['bm25']==ranking
                timings.append(again['timings'])
            r={'query':q,'ranking':ranking,'papers':{x['doc_id']:response['papers'][x['doc_id']] for x in ranking[:10]},'config':response['config'],'retrieval_corpus':response['retrieval_corpus'],'provenance':{'bm25':response['provenance']['bm25']},'timings':timings}
            dump(target,r)
        papers={p['doc_id']:p for p in load(DENSE/f'{qid}_pool.json')};papers.update(r['papers'])
        ids=sorted(papers);random.Random('bm25-subset-20261023:'+qid).shuffle(ids)
        dump(OUT/f'{qid}_pool.json',[papers[pid] for pid in ids])
        known={**prior_all[qid],**prior_dense[qid]}
        judgments[qid]={pid:{**known[pid],'origin':'previous identical-query assessment; original depth retained'} for pid in ids if pid in known}
        missing=[papers[pid] for pid in ids if pid not in known]
        dump(OUT/f'{qid}_unjudged.json',{'query':q,'papers':missing})
        print(qid,'BM25 results',len(r['ranking'][:10]),'shared pool',len(ids),'new judgments',len(missing),flush=True)
    if not (OUT/'judgments.json').exists():dump(OUT/'judgments.json',judgments)
    assert before==hashes()
    dump(OUT/'manifest.json',{'created_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'source_before':before,'source_after':hashes(),'dense_snapshot_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in DENSE.glob('*.json')},'protocol':'Only BM25 evaluated. Existing API rankings; exact frozen queries; same 646042-paper subset. API dense and hybrid outputs discarded. Shared judgment pool extends saved dense pools; no dense reruns or changed rankings.','query_sha256':hashlib.sha256((OUT/'queries.json').read_bytes()).hexdigest()})

def report():
    queries=load(OUT/'queries.json');js=load(OUT/'judgments.json');manifest=load(OUT/'manifest.json')
    assert hashes()==manifest['source_before']==manifest['source_after']
    assert manifest['query_sha256']==hashlib.sha256((OUT/'queries.json').read_bytes()).hexdigest()
    for name,digest in manifest['dense_snapshot_hashes'].items():assert hashlib.sha256((DENSE/name).read_bytes()).hexdigest()==digest
    details={};flat=[]
    from email.utils import parsedate_to_datetime
    from evaluation.corpus import ML_CATEGORIES
    for q in queries:
        qid=q['id'];r=load(OUT/f'{qid}_bm25.json');pool=load(OUT/f'{qid}_pool.json')
        assert {p['doc_id'] for p in pool}==set(js[qid]),(qid,'unjudged papers')
        grades={pid:j['grade'] for pid,j in js[qid].items()}
        assert all(type(g)==int and 0<=g<=3 for g in grades.values())
        assert all(j['reason'].strip() for j in js[qid].values())
        for p in r['papers'].values():
            assert set(p['categories'])&set(ML_CATEGORIES)
            assert parsedate_to_datetime(p['submitted_date']).year>=2012
        ranking=[x['doc_id'] for x in r['ranking']]
        m=evaluate(ranking,ranking,grades,10);m.pop('candidate_pooled_recall')
        m['precision_at_5']=evaluate(ranking,ranking,grades,5)['precision_at_k']
        m['anchor_rank_at_100']=ranking.index(q['anchor'])+1 if q['anchor'] in ranking else None
        m['bm25_ms']=statistics.median(t['bm25_ms'] for t in r['timings'][1:]);m['pool_size']=len(pool)
        assert not m['provisional'];details[qid]=m;flat.append({'query_id':qid,**m})
    keys=['precision_at_5','precision_at_k','ndcg_at_k','mrr_at_k','pooled_recall_at_k']
    aggregate={k:statistics.mean(d[k] for d in details.values() if d[k] is not None) for k in keys}
    aggregate['median_bm25_ms']=statistics.median(d['bm25_ms'] for d in details.values())
    aggregate['anchor_hit_at_100']=statistics.mean(d['anchor_rank_at_100'] is not None for d in details.values())
    sensitivity={str(th):statistics.mean(sum(js[q['id']][x['doc_id']]['grade']>=th for x in load(OUT/f'{q["id"]}_bm25.json')['ranking'][:10])/10 for q in queries) for th in [1,2,3]}
    dump(OUT/'metrics.json',{'aggregate':aggregate,'per_query':details,'precision_threshold_sensitivity':sensitivity})
    with (OUT/'metrics.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    lines=['# BM25S evaluation on the matched ML subset','',
      'BM25S only, on the **same ten unchanged natural-language questions** and **646,042-paper subset** used in the Qwen–SPECTER dense comparison. All top-ten results have relevance judgments. Existing retrieval behavior and earlier reports are unchanged.','',
      '**Relevance grades are provisional assistant assessments, not independent human validation.** Identical query–paper grades are reused with their original assessment depth; new papers are assessed from full abstracts in shuffled, rank-hidden pools.','',
      '## Overall results','','| P@5 | P@10 | nDCG@10 | MRR@10 | Pooled recall@10 | Anchor hit@100 | Warm BM25 latency |','|---:|---:|---:|---:|---:|---:|---:|',
      '| '+' | '.join(f'{aggregate[k]:.3f}' for k in keys+['anchor_hit_at_100'])+f' | {aggregate["median_bm25_ms"]:.1f} ms |','',
      'Scores are arithmetic means across queries. The shared judgment pool is the union of BM25 top ten and the previously saved Qwen/SPECTER top tens. Adding BM25 papers expands the pool: **nDCG and pooled recall must not be directly compared with the older two-model report**, whose denominators differ. P@k and MRR use the same fixed grades and remain interpretable across reports. Only BM25 is scored in this report.','',
      '## Query results','','| Query | P@5 | P@10 | nDCG@10 | MRR@10 | Pooled recall@10 | Anchor rank /100 | BM25 ms |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for q in queries:
        d=details[q['id']];lines.append('| '+q['id']+' | '+' | '.join(f'{d[k]:.3f}' for k in keys)+f' | {d["anchor_rank_at_100"] or "-"} | {d["bm25_ms"]:.1f} |')
    lines+=['','## Protocol and calculations','',
      '- Query definitions and criteria are copied unchanged from reports/dense_comparison_v1/queries.json. No technical-name rewriting, query expansion or title boosts were added.','- Existing full-index BM25S Lucene scoring, English stemming/stopwords, doubled title plus abstract, 100 candidates and top ten evaluated. The existing canonical weight mask restricts results to the six ML categories and first submissions in 2012 or later.','- This uses the existing full-index IDF statistics with subset filtering; it is not a new BM25 index fitted to the subset. Both old and current dense comparisons use the same selected papers.','- Existing API /api/search is called three times per query. Only its BM25 rankings and bm25_ms timing are used. Dense encoding, Qdrant, fusion, model loading, corpus setup and metadata times are excluded. The other API branches still execute but are not evaluated.','- All three BM25 rankings were identical per query. Warm latency is the median of repeats two and three, followed by the median across questions; this is a small local timing sample, not a controlled production benchmark.','- Grades: 0 irrelevant; 1 background or missing a required facet; 2 useful; 3 direct answer. Binary relevant means grade >=2. Existing historical assessment depths are preserved beside individual judgments.','- Precision@k = relevant top-k count / k. Short lists still use k as denominator.','- nDCG@10 uses gains 2^grade - 1, divided by log2(rank+1), normalized by the ideal top ten from this shared graded pool.','- MRR@10 = reciprocal rank of the first relevant result, or zero if none is retrieved. Pooled recall@10 = top-ten relevant count / all relevant papers in the shared pool; this is not full-corpus recall.','- Anchor hit@100 = fraction of questions retrieving their single previously selected example within 100 candidates. Anchors were not automatically inserted or assigned relevance.','- Binary precision sensitivity (minimum relevant grade → P@10): '+json.dumps(sensitivity)+'.','',
      '## Top-ten papers and full abstracts','']
    for q in queries:
        qid=q['id'];r=load(OUT/f'{qid}_bm25.json')
        lines += [f'### {qid}: {q["query"]}','','**Relevance criterion:** '+q['criterion'],'',f'**Anchor:** [arXiv:{q["anchor"]}](https://arxiv.org/abs/{q["anchor"]}). Shared pool: {details[qid]["pool_size"]} papers.','']
        for rank,item in enumerate(r['ranking'][:10],1):
            p=r['papers'][item['doc_id']];j=js[qid][p['doc_id']]
            lines += [f'#### {rank}. {p["title"].replace(chr(10)," ")}',f'[arXiv:{p["doc_id"]}](https://arxiv.org/abs/{p["doc_id"]}) · BM25 score {item["score"]:.6f} · grade **{j["grade"]}**','', '**Abstract:** '+p['abstract'],'','**Assessment:** '+j['reason']+' ('+j.get('depth','full abstract')+').','']
    (OUT/'evaluation_report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(aggregate,indent=2));print(OUT/'evaluation_report.md')

if __name__=='__main__':{'collect':collect,'report':report}[sys.argv[1]]()
