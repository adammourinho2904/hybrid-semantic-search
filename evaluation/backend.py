from pathlib import Path
import json,time,threading,sqlite3,uuid,hashlib,os,csv,io
from contextlib import asynccontextmanager,contextmanager
from typing import Literal
from fastapi import FastAPI,HTTPException
from fastapi.responses import FileResponse,Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel,Field,model_validator
from qdrant_client import QdrantClient,models as qm
from .metrics import evaluate,fuse
from .corpus import ML_CATEGORIES,ML_START_YEAR,ml_filter,ml_source_positions
from .dense_encoders import QueryEncoder,COLLECTIONS,qwen_settings,full_qwen_available,dense_collection
from .title_lookup import TitleLookup
from .author_lookup import AuthorLookup
from .search_options import FilterIndex,rank_by_date
from .query_reformulation import QueryReformulator
from collections import OrderedDict
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[1]
COLLECTION='arxiv_specter2_full'
EVAL_DB=ROOT/'datasets/search_evaluation.sqlite3'
PAPERS_DB=ROOT/'datasets/papers.sqlite3'
TITLE_DB=ROOT/'datasets/title_lookup.sqlite3'
AUTHOR_DB=ROOT/'datasets/author_lookup.sqlite3'

def paper_metadata(ids):
    metadata={}
    if ids:
        with paper_connection() as con:
            con.row_factory=sqlite3.Row
            for r in con.execute('SELECT doc_id,title,abstract,authors,categories,submitted_date,update_date FROM papers WHERE doc_id IN ('+','.join('?'*len(ids))+')',ids):
                d=dict(r);d['categories']=json.loads(d['categories'] or '[]');metadata[d['doc_id']]=d
    return metadata

@contextmanager
def connect():
    con=sqlite3.connect(EVAL_DB,timeout=30);con.row_factory=sqlite3.Row
    try:
        with con:yield con
    finally:con.close()

def init_db():
    with connect() as con:
        con.execute('PRAGMA journal_mode=WAL')
        con.executescript('''CREATE TABLE IF NOT EXISTS queries (id TEXT PRIMARY KEY, text TEXT NOT NULL, intent TEXT NOT NULL DEFAULT '', created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, query_id TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS judgments (query_id TEXT NOT NULL, doc_id TEXT NOT NULL, grade INTEGER NOT NULL CHECK(grade BETWEEN 0 AND 3), updated_at TEXT DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY(query_id,doc_id));''')

def query_id(text,intent=''):
    identity=[' '.join(text.lower().split()),' '.join(intent.lower().split())]
    return hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:24]
@contextmanager
def paper_connection():
    con=sqlite3.connect(f'file:{PAPERS_DB}?mode=ro',uri=True)
    try:yield con
    finally:con.close()

class SearchInput(BaseModel):
    query:str=Field(min_length=1,max_length=2000)
    corpus:Literal['all','ml_2012_plus']='all'
    dense_model:Literal['specter2','qwen3']='specter2'
    intent:str=Field(default='',max_length=4000)
    top_k:int=Field(default=10,ge=5,le=30)
    candidates:int=Field(default=100,ge=30,le=500)
    rrf_k:int=Field(default=60,ge=1,le=1000)
    bm25_weight:float=Field(default=1,ge=0,le=10,allow_inf_nan=False)
    dense_weight:float=Field(default=1,ge=0,le=10,allow_inf_nan=False)
    hnsw_ef:int=Field(default=128,ge=32,le=2048)
    year_min:int|None=Field(default=None,ge=1800,le=2100)
    year_max:int|None=Field(default=None,ge=1800,le=2100)
    categories:list[str]=Field(default_factory=list,max_length=10)
    sort:Literal['relevance','newest','oldest']='relevance'
    recency_boost:bool=False
    recency_strength:float=Field(default=.15,ge=0,le=.5,allow_inf_nan=False)
    recency_half_life:float=Field(default=5,ge=1,le=30,allow_inf_nan=False)
    exact:bool=False
    title_lookup:bool=True
    author_lookup:bool=True
    @model_validator(mode='before')
    @classmethod
    def no_reranking(cls,values):
        if isinstance(values,dict) and values.get('rerank'):
            raise ValueError('Cross-encoder reranking is not enabled in this application.')
        return values
    @model_validator(mode='after')
    def valid(self):
        if self.year_min is not None and self.year_max is not None and self.year_min>self.year_max:raise ValueError('Start year must not exceed end year.')
        if self.sort!='relevance' and self.recency_boost:raise ValueError('Recency boost requires relevance sorting.')
        self.categories=list(dict.fromkeys(self.categories))
        self.query=self.query.strip()
        if not self.query:raise ValueError('Enter a query.')
        if self.bm25_weight+self.dense_weight==0:raise ValueError('At least one fusion weight must be positive.')
        if self.dense_model=='qwen3' and self.corpus!='ml_2012_plus' and not full_qwen_available():raise ValueError('Full Qwen ingestion is not complete. Select ML subset · 2012+.')
        return self

class JudgmentInput(BaseModel):
    query_id:str=Field(min_length=24,max_length=24)
    doc_id:str=Field(min_length=1,max_length=100)
    grade:int|None=Field(default=None,ge=0,le=3)

class Engine:
    def __init__(self):
        self.filters=FilterIndex(PAPERS_DB,ROOT/'datasets/search_filters.sqlite3');self.filter_masks=OrderedDict()
        self.reformulator=QueryReformulator(ROOT/'datasets/query_reformulations.sqlite3',ROOT/'.env.local')
        self.phase='Not initialized';self.error=None;self.ready=False;self.lock=threading.Lock();self.initializing=False
        self.encoder=None;self.active_dense_model=None
        self.titles=TitleLookup(PAPERS_DB,TITLE_DB)
        self.authors=AuthorLookup(PAPERS_DB,ROOT/'datasets/arxiv-metadata-oai-snapshot.json',AUTHOR_DB)
        self.client=QdrantClient(url=os.environ.get('QDRANT_URL','http://localhost:6333'),timeout=180)
    def initialize(self):
        if self.ready or self.initializing:return
        self.initializing=True;self.error=None
        try:
            import numpy as np,bm25s,Stemmer,torch
            self.phase='Preparing search filters';self.filters.build()
            self.phase='Preparing exact-title index'
            self.titles.build()
            self.phase='Preparing author index'
            self.authors.build()
            self.phase='Loading BM25S index'
            self.bm25=bm25s.BM25.load(str(ROOT/'datasets/bm25s_index_full'),load_corpus=False,mmap=True,show_progress=False)
            self.ids=json.loads((ROOT/'datasets/bm25s_index_full/doc_ids.json').read_text())
            self.stemmer=Stemmer.Stemmer('english')
            self.mask=np.zeros(len(self.ids),dtype=np.float32)
            with paper_connection() as con:
                for (pos,) in con.execute('SELECT source_position FROM papers'):self.mask[pos]=1
            self.canonical_documents=int(self.mask.sum())
            torch.set_num_threads(int(os.environ.get('SEARCH_CPU_THREADS','4')))
            self.ensure_encoder(os.environ.get('SEARCH_DEFAULT_DENSE_MODEL','specter2'))
            self.client.get_collection(COLLECTION)
            self.ready=True;self.phase='Ready'
        except Exception as e:
            self.error=str(e);self.phase='Setup failed'
            import traceback;traceback.print_exc()
        finally:self.initializing=False
    def encode(self,query):
        return self.encoder.encode(query)
    def ensure_encoder(self,name):
        if self.active_dense_model==name and self.encoder is not None:return
        if name=='qwen3':qwen_settings()
        import gc
        # Keep only one large encoder resident on the 16 GB laptop.
        self.encoder=None;self.active_dense_model=None;gc.collect()
        self.phase=f'Loading {"Qwen3" if name=="qwen3" else "SPECTER2"} on CPU'
        encoder=QueryEncoder(name)
        encoder.encode('scientific literature search')
        self.encoder=encoder;self.active_dense_model=name;self.phase='Ready';self.error=None
    def status(self,dense_model=None):
        selected=dense_model or self.active_dense_model or 'specter2'
        collection=dense_collection(selected)
        data={'ready':self.ready,'phase':self.phase,'error':self.error,'collection':collection,'dense_model':selected,
            'loaded_dense_model':self.active_dense_model,'query_encoder':('Qwen3 0.6B' if selected=='qwen3' else 'SPECTER2 adhoc query')+' · CPU',
            'title_lookup_ready':self.titles.ready(),'author_lookup_ready':self.authors.ready(),
            'bm25_documents':len(self.ids) if hasattr(self,'ids') else None,'canonical_documents':getattr(self,'canonical_documents',None)}
        try:
            i=self.client.get_collection(collection)
            data.update(qdrant_status=str(i.status),points_count=i.points_count,indexed_vectors_count=i.indexed_vectors_count,optimizer_status=str(i.optimizer_status))
        except Exception as e:data['qdrant_error']=str(e)
        data['qwen_full_available']=full_qwen_available()
        data['reformulation']=self.reformulator.availability()
        try:qwen_settings();data['qwen_available']=True
        except Exception:data['qwen_available']=False
        return data
    def corpus_settings(self,corpus):
        if corpus=='all':
            return self.mask,None,{'name':'All arXiv','documents':self.canonical_documents}
        if not hasattr(self,'ml_mask'):
            import numpy as np
            mask=np.zeros(len(self.ids),dtype=np.float32)
            with paper_connection() as con:
                for position in ml_source_positions(con):mask[position]=1
            self.ml_mask=mask
            self.ml_documents=int(mask.sum())
        return self.ml_mask,ml_filter(),{'name':'ML subset · 2012+','documents':self.ml_documents,
            'categories':list(ML_CATEGORIES),'first_submission_year_min':ML_START_YEAR,
            'note':'Same category/year rules as searchthearxiv; this local snapshot may differ. BM25 retains its existing full-corpus IDF statistics.'}
    def lookup_options(self,p):
        if not (p.year_min is not None or p.year_max is not None or p.categories or p.sort!='relevance'):return {}
        if not self.filters.ready():raise HTTPException(503,'Search filters are preparing.')
        known={c['id'] for c in self.filters.options()['categories']}
        if set(p.categories)-known:raise HTTPException(422,'Unknown arXiv category.')
        return dict(year_min=p.year_min,year_max=p.year_max,categories=p.categories,sort=p.sort,filter_db=self.filters.index_db)
    def filtered_settings(self,p):
        mask,vfilter,corpus=self.corpus_settings(p.corpus)
        if p.year_min is None and p.year_max is None and not p.categories:return mask,vfilter,corpus
        self.lookup_options(p)
        key=(p.corpus,p.year_min,p.year_max,tuple(sorted(p.categories)))
        if key not in self.filter_masks:
            import numpy as np
            filtered=np.zeros(len(self.ids),dtype=np.float32)
            for pos in self.filters.positions(*key):filtered[pos]=1
            self.filter_masks[key]=filtered
            if len(self.filter_masks)>4:self.filter_masks.popitem(last=False)
        self.filter_masks.move_to_end(key);mask=self.filter_masks[key]
        must=[vfilter] if vfilter else []
        if p.year_min is not None or p.year_max is not None:must.append(qm.FieldCondition(key='submitted_year',range=qm.Range(gte=p.year_min,lte=p.year_max)))
        if p.categories:must.append(qm.FieldCondition(key='categories',match=qm.MatchAny(any=p.categories)))
        return mask,qm.Filter(must=must),{**corpus,'filtered_documents':int(mask.sum())}
    def search(self,p):
        import bm25s
        if not self.ready:raise HTTPException(503,self.error or self.phase)
        if not self.lock.acquire(blocking=False):raise HTTPException(409,'A search is already running. Please wait.')
        try:
            started=time.perf_counter();t=started
            options=self.lookup_options(p)
            title_ids=self.titles.lookup(p.query,p.corpus,p.top_k,**options) if p.title_lookup else []
            title_ms=(time.perf_counter()-t)*1000;t=time.perf_counter()
            author_matches=self.authors.lookup(p.query,p.corpus,p.top_k,**options) if p.author_lookup else []
            author_ms=(time.perf_counter()-t)*1000;t=time.perf_counter()
            self.ensure_encoder(p.dense_model)
            encoder_load_ms=(time.perf_counter()-t)*1000;t=time.perf_counter()
            mask,vector_filter,corpus=self.filtered_settings(p)
            corpus_setup_ms=(time.perf_counter()-t)*1000;t=time.perf_counter()
            tokens=bm25s.tokenize([p.query],stopwords='en',stemmer=self.stemmer,return_ids=False,show_progress=False)
            res,scores=self.bm25.retrieve(tokens,k=p.candidates,weight_mask=mask,show_progress=False)
            bm=[{'doc_id':self.ids[int(pos)],'score':float(score)} for pos,score in zip(res[0],scores[0]) if score>0 and mask[int(pos)]]
            bm_ms=(time.perf_counter()-t)*1000
            t=time.perf_counter();vector=self.encode(p.query);encode_ms=(time.perf_counter()-t)*1000
            collection=dense_collection(p.dense_model)
            t=time.perf_counter();hits=self.client.query_points(collection,query=vector.tolist(),query_filter=vector_filter,limit=p.candidates,with_payload=['doc_id'],search_params=qm.SearchParams(hnsw_ef=p.hnsw_ef,exact=p.exact)).points
            dense=[{'doc_id':h.payload['doc_id'],'score':float(h.score)} for h in hits];dense_ms=(time.perf_counter()-t)*1000
            t=time.perf_counter();hybrid=fuse(bm,dense,p.rrf_k,p.bm25_weight,p.dense_weight);fusion_ms=(time.perf_counter()-t)*1000
            results={'bm25':bm,'dense':dense,'hybrid':hybrid}
            raw_results={name:[dict(x) for x in items] for name,items in results.items()}
            ranking_time=datetime.now(timezone.utc)
            ranking_started=time.perf_counter()
            date_metadata=paper_metadata(list({x['doc_id'] for items in results.values() for x in items})) if p.sort!='relevance' or p.recency_boost else {}
            results={name:rank_by_date(items,date_metadata,p.sort,p.recency_boost and name=='hybrid',p.recency_strength,p.recency_half_life,ranking_time) for name,items in results.items()}
            fusion_ms+=(time.perf_counter()-ranking_started)*1000
            wanted=list(set(title_ids)|{x['doc_id'] for x in author_matches}|{x['doc_id'] for items in results.values() for x in items[:p.top_k]})
            t=time.perf_counter();metadata={}
            metadata=paper_metadata(wanted)
            metadata_ms=(time.perf_counter()-t)*1000
            total_ms=(time.perf_counter()-started)*1000
            status=self.status(p.dense_model)
            return {'id':str(uuid.uuid4()),'query_id':query_id(p.query,p.intent),'query':p.query,'intent':p.intent,'config':p.model_dump(exclude={'query','intent'}),'rankings':results,'papers':metadata,
                    'retrieval_candidates':raw_results,'ranking_reference_time':ranking_time.isoformat(),'retrieval_corpus':corpus,
                    'title_matches':[{'doc_id':pid,'match_type':'normalized_exact_title'} for pid in title_ids],
                    'author_matches':author_matches,
                    'timings':{'title_lookup_ms':title_ms,'author_lookup_ms':author_ms,'encoder_load_ms':encoder_load_ms,'corpus_setup_ms':corpus_setup_ms,'bm25_ms':bm_ms,'query_encoding_ms':encode_ms,'dense_retrieval_ms':dense_ms,'dense_total_ms':encode_ms+dense_ms,'fusion_ms':fusion_ms,'hybrid_pipeline_ms':bm_ms+encode_ms+dense_ms+fusion_ms,'metadata_ms':metadata_ms,'comparison_total_ms':total_ms},
                    'index_status':status,'provenance':{**self.encoder.provenance,'dense_model':p.dense_model,'collection':collection,'bm25':'full Lucene BM25S, English stemming, doubled title','canonical_corpus':'3,215,242 unique papers; final source occurrence'}}
        finally:self.lock.release()

    def assisted_search(self,original,rewrite):
        if not self.ready:raise HTTPException(503,self.error or self.phase)
        if not self.lock.acquire(blocking=False):raise HTTPException(409,'A search is already running. Please wait.')
        try:
            p=SearchInput(query=original['query'],**{k:v for k,v in original['config'].items() if k in SearchInput.model_fields})
            started=time.perf_counter();self.ensure_encoder(p.dense_model)
            _,vector_filter,_=self.filtered_settings(p)
            vector=self.encode(rewrite['reformulated_query'])
            hits=self.client.query_points(dense_collection(p.dense_model),query=vector.tolist(),query_filter=vector_filter,limit=p.candidates,with_payload=['doc_id'],search_params=qm.SearchParams(hnsw_ef=p.hnsw_ef,exact=p.exact)).points
            dense=[{'doc_id':h.payload['doc_id'],'score':float(h.score)} for h in hits]
            bm=original['retrieval_candidates']['bm25']
            assisted=fuse(bm,dense,p.rrf_k,p.bm25_weight,p.dense_weight)
            metadata=paper_metadata([x['doc_id'] for x in assisted])
            reference=datetime.fromisoformat(original['ranking_reference_time'])
            ranked=rank_by_date(assisted,metadata,p.sort,p.recency_boost,p.recency_strength,p.recency_half_life,reference)
            data=json.loads(json.dumps(original));data['id']=str(uuid.uuid4());data['original_run_id']=original['id']
            for key in ('created_at','metrics','judgments'):data.pop(key,None)
            data['config']['ai_assisted']=True;data['rankings']['assisted']=ranked
            data['retrieval_candidates']['assisted_dense']=dense
            data['papers'].update({x['doc_id']:metadata[x['doc_id']] for x in ranked[:p.top_k] if x['doc_id'] in metadata})
            data['reformulation']=rewrite
            data['timings']['assisted_pipeline_ms']=(time.perf_counter()-started)*1000+rewrite['latency_ms']
            return data
        finally:self.lock.release()

engine=Engine()
@asynccontextmanager
async def lifespan(app):
    init_db();threading.Thread(target=engine.initialize,daemon=True).start()
    yield
app=FastAPI(title='Hybrid Semantic Search for Scientific Literature Discovery',lifespan=lifespan)
app.mount('/static',StaticFiles(directory=ROOT/'evaluation/static'),name='static')
@app.get('/')
def home():return FileResponse(ROOT/'evaluation/static/simple.html')
@app.get('/lab')
def lab():return FileResponse(ROOT/'evaluation/static/index.html')
@app.get('/api/status')
def status(dense_model:Literal['specter2','qwen3']|None=None):return engine.status(dense_model)
@app.get('/api/title-lookup')
def title_lookup(query:str,corpus:Literal['all','ml_2012_plus']='all'):
    query=query.strip()
    if not 1<=len(query)<=2000:raise HTTPException(422,'Enter a title of 1–2000 characters.')
    if not engine.titles.ready():raise HTTPException(503,'Exact-title index is not ready.')
    started=time.perf_counter();ids=engine.titles.lookup(query,corpus)
    return {'query':query,'match_type':'normalized_exact_title','papers':paper_metadata(ids),'ids':ids,'latency_ms':(time.perf_counter()-started)*1000}
@app.get('/api/lookup')
def lookup(query:str,mode:Literal['auto','title','author']='auto',corpus:Literal['all','ml_2012_plus']='all',limit:int=10,year_min:int|None=None,year_max:int|None=None,categories:str='',sort:Literal['relevance','newest','oldest']='relevance'):
    query=query.strip()
    if not 1<=len(query)<=2000 or not 1<=limit<=30:raise HTTPException(422,'Enter 1–2000 characters and a result limit of 1–30.')
    try:p=SearchInput(query=query,corpus=corpus,year_min=year_min,year_max=year_max,categories=[c.strip() for c in categories.split(',') if c.strip()],sort=sort)
    except ValueError as error:raise HTTPException(422,str(error)) from error
    options=engine.lookup_options(p)
    started=time.perf_counter()
    title_ids=[];authors=[]
    if mode in ('auto','title'):
        if not engine.titles.ready():raise HTTPException(503,'Title lookup is still preparing.')
        title_ids=engine.titles.lookup(query,corpus,limit,**options)
    if mode in ('auto','author'):
        if mode=='author' and not engine.authors.ready():raise HTTPException(503,'Author lookup is still preparing.')
        authors=engine.authors.lookup(query,corpus,limit,**options)
    ids=list(dict.fromkeys(title_ids+[p['doc_id'] for p in authors]))
    metadata=paper_metadata(ids)
    ids=[x['doc_id'] for x in rank_by_date([{'doc_id':pid,'score':0} for pid in ids],metadata,sort)][:limit]
    allowed=set(ids)
    title_ids=[pid for pid in title_ids if pid in allowed]
    authors=[p for p in authors if p['doc_id'] in allowed]
    return {'query':query,'mode':mode,'title_matches':[{'doc_id':pid,'match_type':'normalized_exact_title'} for pid in title_ids],
            'author_matches':authors,'papers':{pid:metadata[pid] for pid in ids if pid in metadata},'latency_ms':(time.perf_counter()-started)*1000,
            'ordered_ids':ids,'sort':sort,'limit':limit,'author_lookup_ready':engine.authors.ready()}
@app.get('/api/filter-options')
def filter_options():
    try:return engine.filters.options()
    except RuntimeError as error:raise HTTPException(503,str(error)) from error

class ReformulateInput(BaseModel):
    run_id:str=Field(min_length=1,max_length=100)

@app.post('/api/reformulate-search')
def reformulate_search(p:ReformulateInput):
    original=run(p.run_id)
    if original.get('original_run_id'):original=run(original['original_run_id'])
    if original.get('title_matches'):
        return {'status':'skipped','reason':'exact_title_match','original_run_id':original['id']}
    if 'retrieval_candidates' not in original:
        return {'status':'fallback','reason':'rerun_original_search','original_run_id':original['id']}
    try:rewrite=engine.reformulator.reformulate(original['query'])
    except Exception:return {'status':'fallback','reason':'reformulation_unavailable','original_run_id':original['id']}
    if rewrite['status']!='rewritten':return {**rewrite,'original_run_id':original['id']}
    try:data=engine.assisted_search(original,rewrite)
    except Exception:return {**rewrite,'status':'fallback','reason':'assisted_retrieval_unavailable','original_run_id':original['id']}
    with connect() as con:con.execute('INSERT INTO runs(id,query_id,data) VALUES (?,?,?)',(data['id'],data['query_id'],json.dumps(data)))
    return {'status':'rewritten','reformulation':rewrite,'run':run(data['id'])}

@app.post('/api/initialize')
def initialize():
    threading.Thread(target=engine.initialize,daemon=True).start();return {'started':True}
@app.get('/api/runs')
def runs():
    with connect() as con:return [dict(r) for r in con.execute("SELECT r.id,r.query_id,r.created_at,q.text,q.intent,COALESCE(json_extract(r.data,'$.config.dense_model'),'specter2') AS dense_model,COALESCE(json_extract(r.data,'$.config.corpus'),'all') AS corpus FROM runs r JOIN queries q ON q.id=r.query_id ORDER BY r.created_at DESC,r.rowid DESC LIMIT 200")]
@app.post('/api/search')
def search(p:SearchInput):
    try:data=engine.search(p)
    except HTTPException:raise
    except Exception as e:raise HTTPException(500,str(e)) from e
    with connect() as con:
        con.execute('INSERT INTO queries(id,text,intent) VALUES (?,?,?) ON CONFLICT(id) DO UPDATE SET intent=CASE WHEN excluded.intent != \'\' THEN excluded.intent ELSE queries.intent END',(data['query_id'],p.query,p.intent))
        con.execute('INSERT INTO runs(id,query_id,data) VALUES (?,?,?)',(data['id'],data['query_id'],json.dumps(data)))
    return run(data['id'])
@app.get('/api/runs/{run_id}')
def run(run_id:str):
    with connect() as con:
        r=con.execute('SELECT data,created_at FROM runs WHERE id=?',(run_id,)).fetchone()
        if r is None:raise HTTPException(404,'Run not found')
        data=json.loads(r['data']);data['created_at']=r['created_at']
        data['judgments']={r['doc_id']:r['grade'] for r in con.execute('SELECT doc_id,grade FROM judgments WHERE query_id=?',(data['query_id'],))}
    k=data['config']['top_k'];data['metrics']={name:evaluate([x['doc_id'] for x in items],[x['doc_id'] for x in items],data['judgments'],k) for name,items in data['rankings'].items()}
    return data
@app.post('/api/judgments')
def judgment(p:JudgmentInput):
    with connect() as con:
        if not con.execute('SELECT 1 FROM queries WHERE id=?',(p.query_id,)).fetchone():raise HTTPException(404,'Query not found')
        if p.grade is None:con.execute('DELETE FROM judgments WHERE query_id=? AND doc_id=?',(p.query_id,p.doc_id))
        else:con.execute('INSERT INTO judgments(query_id,doc_id,grade) VALUES (?,?,?) ON CONFLICT(query_id,doc_id) DO UPDATE SET grade=excluded.grade,updated_at=CURRENT_TIMESTAMP',(p.query_id,p.doc_id,p.grade))
    return {'saved':True}
@app.get('/api/export')
def export():
    with connect() as con:
        out={'queries':[dict(r) for r in con.execute('SELECT * FROM queries')],'judgments':[dict(r) for r in con.execute('SELECT * FROM judgments')],'runs':[json.loads(r[0]) for r in con.execute('SELECT data FROM runs')]}
    return Response(json.dumps(out,indent=2),media_type='application/json',headers={'Content-Disposition':'attachment; filename="search-evaluation.json"'})
@app.get('/api/metrics.csv')
def metrics_csv():
    with connect() as con:ids=[r[0] for r in con.execute('SELECT id FROM runs ORDER BY created_at')]
    output=io.StringIO();records=[]
    for rid in ids:
        d=run(rid)
        for method,m in d['metrics'].items():
            row={'run_id':rid,'query':d['query'],'method':method,'k':d['config']['top_k'],'corpus':d['config'].get('corpus','all'),'dense_model':d['config'].get('dense_model','specter2'),**d['config'],**m,'encoder_load_ms':d['timings'].get('encoder_load_ms',0),'corpus_setup_ms':d['timings'].get('corpus_setup_ms',0),**d['timings'],'index_status':d['index_status'].get('qdrant_status')}
            records.append(row)
    if records:
        fields=list(dict.fromkeys(key for row in records for key in row))
        writer=csv.DictWriter(output,fieldnames=fields);writer.writeheader();writer.writerows(records)
    return Response(output.getvalue(),media_type='text/csv',headers={'Content-Disposition':'attachment; filename="search-metrics.csv"'})

@app.get('/api/summary')
def summary():
    """Macro means: latest run per query within each identical experiment configuration."""
    with connect() as con:rows=con.execute('SELECT id FROM runs ORDER BY created_at DESC,rowid DESC').fetchall()
    groups={};seen=set()
    for row in rows:
        d=run(row[0]);d['config'].setdefault('corpus','all');d['config'].setdefault('dense_model','specter2');key=json.dumps(d['config'],sort_keys=True)
        identity=(key,d['query_id'])
        if identity in seen:continue
        seen.add(identity)
        group=groups.setdefault(key,{'config':d['config'],'queries':0,'judged_queries':0,'methods':{n:[] for n in d['rankings']}})
        group['queries']+=1
        if not d['judgments']:continue
        group['judged_queries']+=1
        for name,metrics in d['metrics'].items():group['methods'].setdefault(name,[]).append(metrics)
    output=[]
    keys=['precision_at_k','ndcg_at_k','mrr_at_k','pooled_recall_at_k','candidate_pooled_recall']
    for group in groups.values():
        methods={}
        for name,items in group['methods'].items():
            means={};denominators={}
            for key in keys:
                vals=[x[key] for x in items if x[key] is not None]
                means[key]=sum(vals)/len(vals) if vals else None;denominators[key]=len(vals)
            methods[name]={'means':means,'metric_query_counts':denominators,'fully_judged_queries':sum(not x['provisional'] for x in items)}
        output.append({**group,'methods':methods})
    return output
