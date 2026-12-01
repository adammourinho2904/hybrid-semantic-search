"""Export-only benchmark via the existing API. No relevance judgments or ranking code.

Run inside the project: .venv/bin/python evaluation/arxiv_benchmark_2026/export_benchmark.py
The HTTP service must already be running. Checkpointed requests support reruns.
"""
from pathlib import Path
import argparse,csv,datetime,hashlib,importlib.metadata,json,math,platform,random,re,sqlite3,statistics,subprocess,sys,time,urllib.request,urllib.error,zipfile

OUT=Path(__file__).resolve().parent
ROOT=next((p for p in OUT.parents if (p/'evaluation/backend.py').exists() and (p/'datasets/papers.sqlite3').exists()),None)
MODES={'bm25':('qwen3','bm25'),'specter':('specter2','dense'),'qwen':('qwen3','dense'),'hybrid_specter':('specter2','hybrid'),'hybrid_qwen':('qwen3','hybrid')}
CRITERIA={
'G01':'Investigate why repeated aggregation between connected graph nodes loses information from distant nodes, and why additional layers may not fix this communication bottleneck.',
'G02':'Process an indefinitely long conversation with fixed memory, investigating why retaining a few initial tokens helps when older context is evicted.',
'G03':'Estimate the number of database rows satisfying joint filters when columns are dependent, learning those dependencies without labeled answers for every possible query.',
'G04':'Learn decisions from a fixed historical dataset without new environment interaction, while avoiding overoptimistic values for actions poorly represented in the data.',
'G05':'Update a specific factual association in a pretrained language model by a localized internal change, avoiding full retraining and preserving unrelated knowledge.',
'G06':'Maintain a compact set-membership structure against an adaptive adversary that deliberately selects absent items to cause false positives.',
'G07':'Investigate whether exchanged neural-network training updates can reveal or reconstruct original private images or text despite not sharing raw examples.',
'G08':'Reconstruct a medical image from incomplete scanner measurements through iterative generative refinement while enforcing agreement with the observed measurements.',
'G09':'Automatically locate hand-drawn ancient pottery illustrations in archaeological publications and convert them into structured searchable records.',
'G10':'Detect hidden empty chambers inside the Great Pyramid with naturally arriving cosmic particles, without excavation or drilling.',
'G11':'Use long-distance telecommunications optical cable to sense earthquakes through small physical changes, with compatibility with ordinary data transmission.',
'G12':'Adapt a classifier using only unlabeled deployment images when category frequencies change but the within-category image distributions remain stable.'}

def load(p):return json.loads(p.read_text())
def write(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def log(message):
    line=f'{now()} {message}';print(line,flush=True)
    with (OUT/'execution.log').open('a') as f:f.write(line+'\n')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def canonical(pid):return re.sub(r'v\d+$','',str(pid).removeprefix('arXiv:'))
def request(base,path,body=None):
    data=None if body is None else json.dumps(body,ensure_ascii=False).encode()
    req=urllib.request.Request(base+path,data=data,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=600) as response:return json.load(response)
def engine_hashes(root):
    return {str(p.relative_to(root)):sha(p) for p in sorted((root/'evaluation').rglob('*')) if p.is_file() and p.suffix in ('.py','.js','.html','.css') and OUT not in p.parents}
def csv_write(path,rows,fieldnames=None):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fieldnames or (list(rows[0]) if rows else []));w.writeheader();w.writerows(rows)
def jsonl(path,rows):
    with path.open('w') as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
def percent(values,p):
    a=sorted(values);i=(len(a)-1)*p;lo=math.floor(i);hi=math.ceil(i)
    return a[lo]+(a[hi]-a[lo])*(i-lo)
def table(headers,rows):
    clean=lambda x:str(x).replace('|','\\|').replace('\n',' ')
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(clean(x) for x in row)+' |' for row in rows])

def call(base,key,body,kind):
    path=OUT/'raw_calls'/f'{key}.json'
    if path.exists():
        saved=load(path);assert saved['request']==body and saved['kind']==kind;return saved
    begin=now();start=time.perf_counter()
    try:
        raw=request(base,'/api/search',body)
        # API may attach its ordinary evaluation UI fields. They are never exported/used.
        allowed=('id','query_id','query','intent','config','rankings','papers','timings','retrieval_corpus','index_status','provenance')
        response={k:raw[k] for k in allowed if k in raw}
        result={'call_id':key,'kind':kind,'request':body,'started_at_utc':begin,'wall_latency_ms':(time.perf_counter()-start)*1000,'status':'ok','response':response}
        assert response['query']==body['query'],'API changed submitted query text'
        assert response.get('intent','')=='','No hidden hints permitted'
    except Exception as e:
        result={'call_id':key,'kind':kind,'request':body,'started_at_utc':begin,'wall_latency_ms':(time.perf_counter()-start)*1000,'status':'error','error':str(e)}
    write(path,result);log(f'{key} {result["status"]} {result["wall_latency_ms"]:.1f} ms')
    return result

def metadata_db(root):
    db=sqlite3.connect(f'file:{root/"datasets/papers.sqlite3"}?mode=ro',uri=True);db.row_factory=sqlite3.Row;return db

def preflight(root,base,spec):
    manifest_path=OUT/'manifest.json'
    if manifest_path.exists():
        m=load(manifest_path);assert m['source_hashes']==engine_hashes(root),'Source changed since freeze'
        assert m['query_specification_sha256']==sha(OUT/'query_specification.json')
        return m,load(OUT/'queries.json')
    log('Preflight: reading live API schema, collection configs and direct anchor lookups')
    schema=request(base,'/openapi.json');write(OUT/'configuration/openapi.json',schema)
    properties=schema['components']['schemas']['SearchInput']['properties']
    defaults={k:v['default'] for k,v in properties.items() if 'default' in v}
    statuses={m:request(base,'/api/status?dense_model='+m) for m in ('qwen3','specter2')}
    assert all(s['ready'] and s['qdrant_status']=='green' and s['optimizer_status']=='ok' for s in statuses.values()),statuses
    assert len({s['canonical_documents'] for s in statuses.values()})==1
    assert all(s['canonical_documents']==s['points_count'] for s in statuses.values()),'Corpus sizes differ'
    collections={m:s['collection'] for m,s in statuses.items()}
    qdrant_url='http://127.0.0.1:6333'
    # This project uses the default local Qdrant address; runtime collections are verified below.
    infos={m:request(qdrant_url,'/collections/'+c)['result'] for m,c in collections.items()}
    db=metadata_db(root);db_count=db.execute('SELECT COUNT(*) FROM papers').fetchone()[0]
    assert db_count==statuses['qwen3']['canonical_documents']
    ids=load(root/'datasets/bm25s_index_full/doc_ids.json')
    sys.path.insert(0,str(root));from scripts.ingest_qwen import point_id
    from qdrant_client import QdrantClient
    client=QdrantClient(url=qdrant_url,timeout=120)
    anchors=sorted({q['anchor_arxiv_id'] for q in spec})
    present={m:{canonical(x.payload['doc_id']) for x in client.retrieve(c,[point_id(pid) for pid in anchors],with_payload=True,with_vectors=False)} for m,c in collections.items()}
    details={}
    for pid in anchors:
        row=db.execute('SELECT * FROM papers WHERE doc_id=?',(pid,)).fetchone()
        fields=dict(row) if row else {};bm=bool(row is not None and ids[fields['source_position']]==pid)
        indexed={'bm25':bm,**{m:pid in vv for m,vv in present.items()}}
        details[pid]={'arxiv_id':pid,'title':fields.get('title'),'indexed':all(indexed.values()),'presence_by_index':indexed,
          'available_document_fields':sorted(k for k,v in fields.items() if v is not None),'metadata_source':'datasets/papers.sqlite3 canonical final source occurrence',
          'published_date':fields.get('submitted_date'),'updated_date':fields.get('update_date')}
    queries=[{**q,'anchor_indexed':details[q['anchor_arxiv_id']]['indexed'],'anchor_title':details[q['anchor_arxiv_id']]['title']} for q in spec]
    write(OUT/'anchor_metadata_checks.json',details);write(OUT/'queries.json',queries)
    db.close();del ids
    bm_params=load(root/'datasets/bm25s_index_full/params.index.json')
    qw=load(root/'datasets/qwen_full/run_manifest.json');qsub=load(root/'datasets/qwen3_embeddings_ml_2012_plus/run_manifest.json')
    sp=load(root/'reports/specter_alignment_diagnostic.json')
    spectral={k:sp[k] for k in ('base','base_revision','document_adapter','active_adapters','pooling','input_format','precision','caveat')}
    receipts=['datasets/qwen_full/run_manifest.json','datasets/qwen3_embeddings_ml_2012_plus/run_manifest.json','reports/qwen_full_ingestion.json','reports/qdrant_ingestion.json','reports/specter_alignment_diagnostic.json']
    index_files={p.name:{'bytes':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns,**({'sha256':sha(p)} if p.suffix=='.json' else {})} for p in (root/'datasets/bm25s_index_full').iterdir() if p.is_file()}
    try:commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,stderr=subprocess.DEVNULL,text=True).strip()
    except subprocess.CalledProcessError:commit=None
    source_hashes=engine_hashes(root)
    m={'created_at_utc':now(),'source_repository_commit':commit,'source_hashes':source_hashes,'source_tree_fingerprint':hashlib.sha256(json.dumps(source_hashes,sort_keys=True).encode()).hexdigest(),
       'query_specification_sha256':sha(OUT/'query_specification.json'),'task_instructions_sha256':sha(OUT/'task_instructions.md'),
       'corpus':{'name':'all canonical arXiv','canonical_papers':db_count,'bm25_source_rows':bm_params['num_docs'],'date_or_category_filter':None,'deduplication':'canonical arXiv ID, final source occurrence','snapshot_receipts':{p:sha(root/p) for p in receipts},'snapshot_note':'Receipt hashes and live collection configs/counts identify the artifacts; this export does not rehash all stored vector values.'},
       'bm25':{'settings':bm_params,'tokenization':{'stopwords':'en','stemmer':'English PyStemmer','implementation':'bm25s.tokenize','document_fields':'doubled title plus abstract; existing index'},'canonical_mask':'paper source_position in canonical metadata DB','index_files':index_files},
       'specter':{'query_model':'allenai/specter2_base','query_adapter':'allenai/specter2_adhoc_query','query_adapter_activation':'load_adapter(source=hf,set_active=True) in current production QueryEncoder; each measured API response records provenance','document_contract_evidence':spectral,'dimensions':infos['specter2']['config']['params']['vectors']['size'],'collection':collections['specter2'],'query_pooling':'CLS','query_max_length':512,'query_normalization':'L2','query_input':'original query, no extra prefix','document_input':'title [SEP] abstract','compatibility':'same SPECTER2 base family; proximity document adapter allenai/specter2 with ad-hoc query adapter; existing sample reproduction audit is evidence, not an exhaustive checkpoint provenance proof'},
       'qwen':{'query_model':qw['settings']['model_id'],'document_model':qw['settings']['model_id'],'model_revision':qw['settings']['model_revision'],'dimensions':qw['settings']['embedding_dim'],'collection':collections['qwen3'],'settings':qw['settings'],'subset_run_fingerprint':qsub['run_fingerprint'],'remaining_run_fingerprint':qw['run_fingerprint']},
       'qdrant_collections':infos,'runtime_status_before':statuses,'api_default_configuration':defaults,
       'fusion':{'implementation':'existing evaluation.metrics.fuse called by Engine.search','algorithm':'RRF','constant':defaults['rrf_k'],'bm25_weight':defaults['bm25_weight'],'dense_weight':defaults['dense_weight'],'candidates_per_branch':defaults['candidates']},
       'recency_ranking':{'enabled':False,'configuration':None,'evidence':'production Engine.search sorts by existing lexical/dense/RRF output; no date reweighting is implemented'},'reranker':{'enabled':False,'configuration':None},
       'automatic_rewriting':False,'spelling_correction':False,'query_expansion':False,
       'mode_mapping':MODES,'unavailable_modes':[{'mode':'hybrid_three_way','reason':'No existing three-branch fusion in Engine.search; not implemented for this benchmark.'}],
       'retrieval_depth':20,'request_overrides':['query','dense_model','top_k=20'],'candidate_generation_depth':defaults['candidates'],'exact_vector_search':defaults['exact'],'hnsw_ef':defaults['hnsw_ef'],
       'timing_methodology':{'repeats':3,'warmup':'one unscored comparison request before every encoder block (six total); all three internal branches execute','clock':'time.perf_counter around full HTTP POST and JSON response read','wall_scope':'bundled comparison API: BM25+dense+RRF+metadata+status+serialization/transport, not standalone mode latency','mode_standalone_wall_latency_ms':None,'component_scopes':{'bm25':'bm25_ms','specter':'dense_total_ms','qwen':'dense_total_ms','hybrid_specter':'hybrid_pipeline_ms','hybrid_qwen':'hybrid_pipeline_ms'},'model_load':'separately recorded by API; warmed before measured requests','block_order':['qwen3,specter2','specter2,qwen3','qwen3,specter2'],'query_order':'deterministic shuffle seeded42+repeat','concurrency':1,'primary_ranking':'first successful measured call for the relevant encoder; BM25 uses qwen3 bundle, fallback specter2 only if qwen unavailable'},
       'blinding':{'seed':'42:<query_id> passed to random.Random after sorting canonical IDs','paper_labels':'P1..Pn in shuffled order, stable per query','criterion_source':'prewritten research need; no anchors, modes or expected-paper titles','intrinsic_text':'paper text preserved even if its own title/abstract mentions a model name'},
       'prior_judgments_used':False,'evaluation':'export only; no semantic judgments or judgment-dependent metrics',
       'runtime_environment':{'python':platform.python_version(),'platform':platform.platform(),'packages':{k:importlib.metadata.version(k) for k in ('bm25s','torch','transformers','adapters','qdrant-client')}}}
    write(OUT/'configuration/benchmark_config.json',{'mode_mapping':MODES,'criteria':CRITERIA,'repeats':3,'pool_seed':42,'top_k':20})
    write(manifest_path,m);log(f'Preflight complete: {len(anchors)} anchors, {sum(d["indexed"] for d in details.values())} indexed in all three indexes, corpus {db_count:,}')
    return m,queries

def run(root,base,spec,m):
    for repeat,order in enumerate((('qwen3','specter2'),('specter2','qwen3'),('qwen3','specter2')),1):
        for model in order:
            warm=call(base,f'warmup-r{repeat}-{model}',{'query':'scientific literature search','dense_model':model,'top_k':20},'warmup')
            if repeat==1:
                # top_k affects metadata only in the actual production implementation; verify it.
                for depth in (10,20):call(base,f'depth-control-{model}-{depth}',{'query':spec[0]['query_text'],'dense_model':model,'top_k':depth},'depth_control')
            queries=spec.copy();random.Random(42+repeat).shuffle(queries)
            for q in queries:call(base,f'{q["query_id"]}-{model}-r{repeat}',{'query':q['query_text'],'dense_model':model,'top_k':20},'measured')
    assert engine_hashes(root)==m['source_hashes'],'Engine source changed during run'

def export(root,spec,m):
    all_calls=[load(p) for p in sorted((OUT/'raw_calls').glob('*.json'))]
    calls=[c for c in all_calls if c['kind']=='measured'];assert len(calls)==144
    by_key={c['call_id']:c for c in calls};primary={};repeat_rows=[];errors=[];instability=[];actual_provenance={}
    defaults=m['api_default_configuration']
    for c in calls:
        if c['status']!='ok':errors.append({'call_id':c['call_id'],'error':c['error']});continue
        r=c['response'];model=c['request']['dense_model'];actual_provenance[model]=r['provenance']
        assert r['retrieval_corpus']['documents']==m['corpus']['canonical_papers']
        assert r['provenance']['collection']==m['runtime_status_before'][model]['collection']
        for key,val in defaults.items():
            if key not in ('top_k','dense_model','intent'):assert r['config'][key]==val,(key,r['config'],defaults)
    for q in spec:
        qid=q['query_id']
        for mode,(model,branch) in MODES.items():
            candidates=[by_key[f'{qid}-{model}-r{n}'] for n in (1,2,3)]
            good=[c for c in candidates if c['status']=='ok']
            if mode=='bm25' and not good:
                candidates=[by_key[f'{qid}-specter2-r{n}'] for n in (1,2,3)];good=[c for c in candidates if c['status']=='ok']
            if not good:
                primary[qid,mode]={'query_id':qid,'mode':mode,'status':'error','requested_k':20,'returned_count':0,'wall_latency_ms':None,'api_component_timings_ms':{},'error':'; '.join(c.get('error','unknown error') for c in candidates),'results':[]}
                for c in candidates:
                    row={'query_id':qid,'variant':q['variant'],'mode':mode,'repeat':int(c['call_id'].rsplit('r',1)[1]),'status':c['status'],'source_api_call_id':c['call_id'],'wall_latency_ms':c['wall_latency_ms'],'wall_latency_scope':'bundled three-branch API request','standalone_mode_wall_latency_ms':None,'top20_same_as_primary':None,'scores_same_as_primary':None,'error':c.get('error')}
                    row.update({k:None for k in ('encoder_load_ms','corpus_setup_ms','bm25_ms','query_encoding_ms','dense_retrieval_ms','dense_total_ms','fusion_ms','hybrid_pipeline_ms','metadata_ms','comparison_total_ms')});repeat_rows.append(row)
                continue
            first=good[0];r=first['response'];values=r['rankings'][branch][:20]
            ids=[canonical(x['doc_id']) for x in values];assert len(ids)==len(set(ids)),(qid,mode,'canonical duplicate ranked IDs')
            primary[qid,mode]={'query_id':qid,'mode':mode,'status':'ok','requested_k':20,'returned_count':len(values),'wall_latency_ms':first['wall_latency_ms'],
              'wall_latency_scope':'entire bundled comparison HTTP request; not isolated mode','standalone_mode_wall_latency_ms':None,'api_component_timings_ms':r['timings'],'source_api_call_id':first['call_id'],'source_api_run_id':r['id'],
              'results':[{'rank':i,'arxiv_id':canonical(v['doc_id']),'raw_score':v.get('score')} for i,v in enumerate(values,1)]}
            for c in candidates:
                rr=c.get('response',{});ranking=rr.get('rankings',{}).get(branch,[])[:20];now_ids=[canonical(x['doc_id']) for x in ranking]
                stable=now_ids==ids if c['status']=='ok' else None
                score_equal=ranking==values if c['status']=='ok' else None
                if stable is False:instability.append({'query_id':qid,'mode':mode,'call_id':c['call_id'],'primary_call_id':first['call_id'],'primary_ids':ids,'repeat_ids':now_ids})
                row={'query_id':qid,'variant':q['variant'],'mode':mode,'repeat':int(c['call_id'].rsplit('r',1)[1]),'status':c['status'],'source_api_call_id':c['call_id'],'wall_latency_ms':c['wall_latency_ms'],'wall_latency_scope':'bundled three-branch API request','standalone_mode_wall_latency_ms':None,'top20_same_as_primary':stable,'scores_same_as_primary':score_equal,'error':c.get('error')}
                fields=('encoder_load_ms','corpus_setup_ms','bm25_ms','query_encoding_ms','dense_retrieval_ms','dense_total_ms','fusion_ms','hybrid_pipeline_ms','metadata_ms','comparison_total_ms')
                row.update({k:rr.get('timings',{}).get(k) for k in fields});repeat_rows.append(row)
    results=[primary[q['query_id'],mode] for q in spec for mode in MODES];jsonl(OUT/'results.jsonl',results);csv_write(OUT/'latencies.csv',repeat_rows)
    # Verify display-depth control without changing ranking algorithms/candidates.
    depth=[]
    for model in ('qwen3','specter2'):
        a=load(OUT/'raw_calls'/f'depth-control-{model}-10.json');b=load(OUT/'raw_calls'/f'depth-control-{model}-20.json')
        item={'model':model,'status':'unavailable' if a['status']!='ok' or b['status']!='ok' else 'checked','rankings_and_scores_identical':None}
        if item['status']=='checked':item['rankings_and_scores_identical']=a['response']['rankings']==b['response']['rankings'];assert item['rankings_and_scores_identical'],'top20 changed upstream rankings'
        depth.append(item)
    papers=[];query_papers={};db=metadata_db(root);checks=load(OUT/'anchor_metadata_checks.json');summary=[];anchors=[]
    for q in spec:
        qid=q['query_id'];pool={}
        for mode in MODES:
            for x in primary[qid,mode]['results']:
                pid=x['arxiv_id'];row=db.execute('SELECT doc_id,title,abstract,submitted_date,update_date,categories FROM papers WHERE doc_id=?',(pid,)).fetchone()
                if row:
                    d=dict(row);paper={'query_id':qid,'arxiv_id':pid,'title':d['title'],'abstract_full':d['abstract'],'published_date':d['submitted_date'],'updated_date':d['update_date'],'categories':json.loads(d['categories']),'metadata_source':'datasets/papers.sqlite3 canonical indexed document'}
                else:paper={'query_id':qid,'arxiv_id':pid,'title':None,'abstract_full':None,'published_date':None,'updated_date':None,'categories':None,'metadata_source':'missing from canonical metadata DB'}
                if pid in pool:assert pool[pid]==paper
                pool[pid]=paper
        query_papers[qid]=pool;papers.extend(pool.values())
        ids=sorted(pool);random.Random('42:'+qid).shuffle(ids);labels={pid:f'P{i}' for i,pid in enumerate(ids,1)}
        write(OUT/'blind_id_maps'/f'{qid}.json',labels)
        lines=[f'# {qid} | {q["query_text"]}','','## Evaluation criterion',CRITERIA[q['group_id']],'','## Papers (shuffled)','']
        for pid in ids:
            a=pool[pid];title=a['title'].replace('\n',' ') if a['title'] is not None else '[Title missing]'
            lines.extend([f'### {labels[pid]} | arXiv:{pid} | {title}','Abstract:',a['abstract_full'] if a['abstract_full'] is not None else '[Abstract missing]',''])
        path=OUT/'blind_pools'/f'blind_{qid}.md';path.parent.mkdir(exist_ok=True);path.write_text('\n'.join(lines))
        ranks={mode:{r['arxiv_id']:r['rank'] for r in primary[qid,mode]['results']} for mode in MODES}
        rank_rows=[{'Paper':labels[pid],'arXiv ID':pid,**{mode:ranks[mode].get(pid,'-') for mode in MODES}} for pid in ids]
        folder=OUT/'rank_tables';folder.mkdir(exist_ok=True);csv_write(folder/f'ranks_{qid}.csv',rank_rows,['Paper','arXiv ID',*MODES])
        anchor={'query_id':qid,'anchor_arxiv_id':q['anchor_arxiv_id'],'indexed':q['anchor_indexed']}
        a_check=checks[q['anchor_arxiv_id']]
        for mode,(model,branch) in MODES.items():
            presence=a_check['presence_by_index'];eligible=presence['bm25'] if mode=='bm25' else presence[model] and (presence['bm25'] if branch=='hybrid' else True)
            rank=ranks[mode].get(q['anchor_arxiv_id'])
            anchor[mode+'_rank']=rank if rank else ('-' if eligible else 'not_indexed')
            anchor[mode+'_top10']=rank<=10 if rank else (False if eligible else None)
            anchor[mode+'_top20']=rank<=20 if rank else (False if eligible else None)
        anchors.append(anchor);summary.append({'query_id':qid,'pool_size':len(pool),**{mode:primary[qid,mode]['returned_count'] for mode in MODES},'anchor_indexed':q['anchor_indexed']})
    db.close();jsonl(OUT/'papers.jsonl',papers);csv_write(OUT/'anchor_checks.csv',anchors)
    write(OUT/'instability.json',instability);write(OUT/'configuration/depth_control.json',depth)
    m['completed_at_utc']=now();m['runtime_provenance_from_measured_calls']=actual_provenance;m['source_hashes_unchanged']=engine_hashes(root)==m['source_hashes'];assert m['source_hashes_unchanged']
    if (OUT/'configuration/runtime_backend.json').exists():m['runtime_backend']=load(OUT/'configuration/runtime_backend.json')
    m['export_script_sha256']=sha(Path(__file__))
    m['depth_control']=depth;m['measured_http_calls']=len(calls);m['exported_mode_runs']=len(results);write(OUT/'manifest.json',m)
    validate(spec,m,results,papers,query_papers,summary)
    report(root,m,spec,results,papers,summary,anchors,repeat_rows,calls,errors,instability,depth)
    return summary

def validate(spec,m,results,papers,query_papers,summary):
    supplied=load(OUT/'query_specification.json');assert len(spec)==24 and len(results)==120
    original=dict(re.findall(r'^`(G\d{2}[EN])`: "([^\n]+)"$',(OUT/'task_instructions.md').read_text(),re.M))
    assert {q['query_id']:q['query_text'] for q in spec}==original
    assert [(q['query_id'],q['query_text']) for q in spec]==[(q['query_id'],q['query_text']) for q in supplied]
    canonical_metadata={};missing=[]
    for r in results:
        assert [v['rank'] for v in r['results']]==list(range(1,len(r['results'])+1))
        assert len({v['arxiv_id'] for v in r['results']})==len(r['results'])
        assert r['returned_count']==len(r['results'])
    for a in papers:
        pid=a['arxiv_id'];values={k:v for k,v in a.items() if k!='query_id'}
        if pid in canonical_metadata:assert canonical_metadata[pid]==values
        canonical_metadata[pid]=values
        if a['abstract_full'] is None:missing.append([a['query_id'],pid])
    for q in supplied:
        qid=q['query_id'];pool=query_papers[qid];ids=sorted(pool);random.Random('42:'+qid).shuffle(ids)
        mapping=load(OUT/'blind_id_maps'/f'{qid}.json');assert mapping=={pid:f'P{i}' for i,pid in enumerate(ids,1)}
        text=(OUT/'blind_pools'/f'blind_{qid}.md').read_text();assert text.startswith(f'# {qid} | {q["query_text"]}\n')
        assert len(re.findall(r'^### P\d+ \| arXiv:',text,re.M))==len(pool)
        expected=[f'# {qid} | {q["query_text"]}','','## Evaluation criterion',CRITERIA[q['group_id']],'','## Papers (shuffled)','']
        for pid in ids:
            a=pool[pid];title=a['title'].replace('\n',' ') if a['title'] is not None else '[Title missing]'
            expected.extend([f'### {mapping[pid]} | arXiv:{pid} | {title}','Abstract:',a['abstract_full'] if a['abstract_full'] is not None else '[Abstract missing]',''])
        assert text=='\n'.join(expected),'Blinded document contains added content or altered abstract'
        with (OUT/'rank_tables'/f'ranks_{qid}.csv').open() as f:rank_rows=list(csv.DictReader(f))
        assert len(rank_rows)==len(pool)
        for row in rank_rows:
            pid=row['arXiv ID'];assert row['Paper']==mapping[pid]
            for mode in MODES:
                rr=next(r for r in results if r['query_id']==qid and r['mode']==mode)
                expected_rank=next((a['rank'] for a in rr['results'] if a['arxiv_id']==pid),'-');assert row[mode]==str(expected_rank)
    write(OUT/'validation.json',{'status':'passed','queries_unchanged':24,'mode_records':120,'contiguous_unique_ranks':True,'consistent_metadata':True,'complete_indexed_abstracts_preserved':True,'blinded_labels_match_tables':True,'no_exporter_added_ranks_modes_scores_grades_or_anchor_flags_in_blind_files':True,'intrinsic_paper_text_preserved':True,'prior_relevance_judgments_used':False,'relevance_metrics_computed':False,'engine_source_unchanged':m['source_hashes_unchanged'],'query_paper_pairs':len(papers),'unique_papers_across_queries':len(canonical_metadata),'missing_abstracts':missing,'independent_query_groups':12,'query_variants':24})

def report(root,m,spec,results,papers,summary,anchors,latencies,calls,errors,instability,depth):
    wall=[]
    for model in ('qwen3','specter2'):
        data=[c['wall_latency_ms'] for c in calls if c['request']['dense_model']==model and c['status']=='ok']
        if data:wall.append([model,len(data),f'{statistics.median(data):.1f}',f'{percent(data,.95):.1f}'])
    comp=[]
    for mode in MODES:
        key=m['timing_methodology']['component_scopes'][mode];vals=[r[key] for r in latencies if r['mode']==mode and r['status']=='ok' and r[key] is not None]
        if vals:comp.append([mode,key,len(vals),f'{statistics.median(vals):.1f}',f'{percent(vals,.95):.1f}'])
    checks=load(OUT/'anchor_metadata_checks.json');core_ok=sum(r['status']=='ok' for r in results)
    lines=['# arXiv retrieval benchmark: run and export report','', '**Export only: no paper relevance judgments, relevance scores or winner declarations.**','',
      f'Completed UTC: {m["completed_at_utc"]}. Corpus: {m["corpus"]["canonical_papers"]:,} canonical papers. Queries:24 strings (12 problems ×expert/natural variants), submitted unchanged. Requested depth:20. Successful primary mode records:{core_ok}/120. Distinct query–paper pairs:{len(papers)}.','',
      '## Retrieval path and configuration','',
      'All searches used the existing `/api/search` endpoint. Each call computes BM25, one dense branch and their existing RRF together. The exporter maps these returned branches to the five requested names; it does not implement retrieval or fusion. BM25 uses the Qwen bundle as its primary measurement, with a documented SPECTER fallback only if unavailable. Full raw rankings are retained in the allowlisted API snapshots. API-attached UI judgments/metrics are discarded and never reused.','',
      f'API defaults preserved: candidates={m["api_default_configuration"]["candidates"]}, RRF k={m["api_default_configuration"]["rrf_k"]}, branch weights={m["api_default_configuration"]["bm25_weight"]}:{m["api_default_configuration"]["dense_weight"]}, ANN ef={m["hnsw_ef"]}, exact={m["exact_vector_search"]}, corpus=all. Only display/metadata depth was requested as20. No date/category filters, recency boost, reranker, spelling correction, rewriting or expansion is active. No production feature was disabled.','',
      'Optional `hybrid_three_way` is unavailable: production implements two-branch RRF only. It was not created or synthesized.','',
      'SPECTER uses `allenai/specter2_base` with `allenai/specter2_adhoc_query` activated by production code; document vectors use compatible `allenai/specter2` proximity representations. A prior vector-reproduction audit supports that document contract but does not prove every historical checkpoint. Qwen uses the pinned model/revision, prefixes and document contract recorded in `manifest.json`. Neither embedding collection was modified.','',
      table(['Encoder','Top10/top20 control','Upstream ranks and scores identical'],[[d['model'],d['status'],d['rankings_and_scores_identical']] for d in depth]),'',
      '## Results and pool counts','',table(['Query','Pool size']+list(MODES)+['Anchor indexed'],[[s['query_id'],s['pool_size']]+[s[k] for k in MODES]+[s['anchor_indexed']] for s in summary]),'',
      f'Anchor corpus coverage: {sum(a["indexed"] for a in checks.values())}/{len(checks)} reference papers present in all three indexes. Direct ID/metadata and deterministic Qdrant point lookups happened before retrieval. Anchor existence/ranks are mechanical known-ID checks, not relevance judgments. Missing anchors are marked ineligible; no anchor was injected into a candidate pool. Full titles, fields and per-index presence are in `anchor_metadata_checks.json`; per-mode top10/top20 status and ranks are in `anchor_checks.csv`.','',
      f'Measured HTTP calls:144 (24 queries ×two encoder bundles ×three repeats). This supplies360 repeated mode-timing records. Six unscored warmups execute all internal branches; four extra depth-control requests check that top20 does not change upstream retrieval. The first successful measured ranking per mode is preserved. Ranking instabilities detected:{len(instability)}. Measured call errors:{len(errors)}. Missing abstracts:{sum(p["abstract_full"] is None for p in papers)}.','',
      '## Latency: timing scopes must not be mixed','',
      '### End-to-end HTTP comparison requests','',
      'Each wall observation includes the full bundled comparison endpoint, including all three branches, metadata/status, serialization and transport. These are **not standalone BM25/dense/hybrid latencies**. Multiple mode rows can reference the same measured request; their wall times are shared observations, not independent measurements. Encoder blocks are warmed before measurements; backend model-loading time is recorded separately.','',
      table(['Encoder bundle','HTTP observations','Median wall ms','P95 wall ms'],wall),'',
      '### API-internal branch pipeline timings','',
      'These exclude HTTP transport/serialization and shared metadata/status. BM25 is lexical retrieval only; dense includes query encoding+vector lookup; hybrid includes BM25+dense+fusion. Both tables use the same timing scope within their own columns. Do not compare a row from this table against an end-to-end row above.','',
      table(['Export mode','Internal timing field','Observations','Median ms','P95 ms'],comp),'',
      'Three repeats per query are a small descriptive sample; pooled medians/P95 have72 observations per mode/bundle. Query wordings form12 paired problems, not24 independent research needs. Measurements describe this laptop’s current cache/memory/load state, not general service throughput. Raw repeated measurements are in `latencies.csv`.','',
      '## Errors, limitations and independent assessment','',
      json.dumps(errors,ensure_ascii=False,indent=2) if errors else 'No measured retrieval-call errors.', '',
      'Any ranking differences are listed in `instability.json`; initial primary rankings were not replaced by a preferred repeat. Missing metadata/abstracts remain null or visibly missing. Canonical arXiv IDs remove version suffixes consistently; no canonical duplicates were found inside ranked exports.','',
      'No earlier relevance labels or evaluation scores were imported, inspected, used or included in the exports. The ordinary API response attaches UI judgments/metrics; these fields are discarded by the exporter. No relevance-based metric, quality ranking or winner was produced by this benchmark. Give the evaluator **only** `blind_pools_only.zip` (or `blind_pools/`) when making judgments; keep the full evidence ZIP, rank tables, anchors and configuration separate until grades are frozen. Blind documents contain only the supplied query, prewritten criterion, shuffled paper IDs/titles and full stored abstracts. Intrinsic model names in scientific text are retained; no exporter-generated modes, ranks, scores, anchor flags or prior grades are added.','',
      'Future independently supplied grades can support nDCG@10 (gain2^grade−1), P@10/P@3, MRR@10, Success@10, pooled relevant-candidate coverage, branch contributions and hybrid comparisons. None is calculated here. Recall over the shared judged pool must be called pooled recall, not corpus recall. Analyze expert/natural variants separately and pair by the12 problem groups.','',
      '## Files and archive','',
      'All outputs, script, configuration and execution log reside under `evaluation/arxiv_benchmark_2026/`. The ZIP contains that complete directory except the archive itself. `checksums.sha256` records included-file hashes. `export_inventory.json` lists every generated path.','',
      'Primary files: `manifest.json`, `queries.json`, `query_specification.json`, `results.jsonl`, `papers.jsonl`, `blind_pools/blind_GxxE.md`, `blind_pools/blind_GxxN.md`, `rank_tables/ranks_GxxE.csv`, `rank_tables/ranks_GxxN.csv`, `blind_id_maps/`, `anchor_checks.csv`, `anchor_metadata_checks.json`, `latencies.csv`, `benchmark_run_report.md`, `validation.json`, `instability.json`, `configuration/`, `raw_calls/`, `export_benchmark.py`, `verify_exports.py`, `execution.log`, `task_instructions.md`, `checksums.sha256`, `export_inventory.json`, `blind_pools_only.zip`, `arxiv_hybrid_benchmark_2026.zip`.','']
    (OUT/'benchmark_run_report.md').write_text('\n'.join(lines));write(OUT/'run_summary.json',summary)

def package(summary):
    archive=OUT/'arxiv_hybrid_benchmark_2026.zip'
    with zipfile.ZipFile(OUT/'blind_pools_only.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted((OUT/'blind_pools').glob('*.md')):z.write(p,arcname=str(Path('blind_pools')/p.name))
    for row in summary:log('SUMMARY '+json.dumps(row,ensure_ascii=False))
    log('Validation passed; all requested export artifacts complete. Preparing ZIP including this execution log.')
    expected=sorted([str(p.relative_to(OUT)) for p in OUT.rglob('*') if p.is_file() and p!=archive and p.name not in ('checksums.sha256','export_inventory.json')]+['checksums.sha256','export_inventory.json'])
    write(OUT/'export_inventory.json',{'files_in_archive':expected,'archive':str(archive),'root_in_archive':OUT.name+'/'})
    # No further execution.log writes after checksumming it.
    included=sorted(p for p in OUT.rglob('*') if p.is_file() and p!=archive and p.name!='checksums.sha256')
    (OUT/'checksums.sha256').write_text(''.join(f'{sha(p)}  {p.relative_to(OUT)}\n' for p in included))
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(OUT.rglob('*')):
            if p.is_file() and p!=archive:z.write(p,arcname=str(Path(OUT.name)/p.relative_to(OUT)))
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    for path in expected:print(OUT/path)
    print('ZIP:',archive,'bytes',archive.stat().st_size)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=ROOT);parser.add_argument('--base-url',default='http://127.0.0.1:8000');args=parser.parse_args()
    root=args.root
    if root is None:raise SystemExit('Run inside the existing project or provide --root /path/to/project')
    spec=load(OUT/'query_specification.json');assert len(spec)==24 and set(q['query_id'] for q in spec)=={f'G{i:02}{v}' for i in range(1,13) for v in ('E','N')}
    log('Starting export-only arXiv benchmark; no relevance judging')
    m,queries=preflight(root,args.base_url,spec);run(root,args.base_url,spec,m);summary=export(root,queries,m);package(summary)

if __name__=='__main__':main()
