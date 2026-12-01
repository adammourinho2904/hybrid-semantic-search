"""Canonical metadata index for consistent pre-retrieval filters and date ranking."""
from pathlib import Path
from contextlib import closing
from datetime import datetime,timezone
from email.utils import parsedate_to_datetime
import json,os,sqlite3,threading
from .corpus import ML_CATEGORIES

VERSION=1

def submission_time(value):
    if not value:return None
    try:
        try:date=parsedate_to_datetime(value)
        except (ValueError,TypeError):date=datetime.fromisoformat(value.replace('Z','+00:00'))
        return (date.replace(tzinfo=timezone.utc) if date.tzinfo is None else date).timestamp()
    except (ValueError,TypeError,OverflowError):return None

def sql_conditions(alias,year_min=None,year_max=None,categories=(),schema=''):
    clauses=[];params=[]
    if year_min is not None:clauses.append(f'{alias}.submitted_year>=?');params.append(year_min)
    if year_max is not None:clauses.append(f'{alias}.submitted_year<=?');params.append(year_max)
    if categories:
        marks=','.join('?' for _ in categories)
        clauses.append(f'EXISTS (SELECT 1 FROM {schema}categories c WHERE c.doc_id={alias}.doc_id AND c.category IN ({marks}))');params.extend(categories)
    return clauses,params

class FilterIndex:
    def __init__(self,papers_db,index_db):
        self.papers_db=Path(papers_db);self.index_db=Path(index_db);self.lock=threading.Lock();self._signature=None
    def signature(self):
        st=self.papers_db.stat();return {'path':str(self.papers_db.resolve()),'size':st.st_size,'mtime_ns':st.st_mtime_ns,'version':VERSION}
    def ready(self):
        if not self.index_db.exists():return False
        try:
            sig=self.signature()
            if sig==self._signature:return True
            with closing(sqlite3.connect(f'file:{self.index_db}?mode=ro',uri=True)) as con:
                stored=json.loads(con.execute("SELECT value FROM metadata WHERE key='signature'").fetchone()[0])
            if stored!=sig:return False
            self._signature=sig;return True
        except (OSError,sqlite3.Error,TypeError,ValueError):return False
    def build(self):
        with self.lock:
            if self.ready():return
            sig=self.signature();tmp=self.index_db.with_name(self.index_db.name+f'.{os.getpid()}.building')
            if tmp.exists():tmp.unlink()
            self.index_db.parent.mkdir(parents=True,exist_ok=True)
            source=sqlite3.connect(f'file:{self.papers_db}?mode=ro',uri=True);out=sqlite3.connect(tmp)
            try:
                out.execute('PRAGMA journal_mode=OFF');out.execute('PRAGMA synchronous=OFF')
                out.execute('CREATE TABLE papers(doc_id TEXT PRIMARY KEY,source_position INTEGER,submitted_year INTEGER,submitted_ts REAL,is_ml INTEGER)')
                out.execute('CREATE TABLE categories(doc_id TEXT,category TEXT,PRIMARY KEY(doc_id,category)) WITHOUT ROWID')
                out.execute('CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT)')
                cursor=source.execute('SELECT doc_id,source_position,submitted_date,categories FROM papers');count=0
                while rows:=cursor.fetchmany(10000):
                    papers=[];cats=[]
                    for pid,pos,date,categories in rows:
                        timestamp=submission_time(date);year=datetime.fromtimestamp(timestamp,timezone.utc).year if timestamp is not None else None
                        categories=json.loads(categories or '[]')
                        papers.append((pid,pos,year,timestamp,int(year is not None and year>=2012 and bool(set(categories)&set(ML_CATEGORIES)))))
                        cats.extend((pid,c) for c in set(categories))
                    out.executemany('INSERT INTO papers VALUES (?,?,?,?,?)',papers);out.executemany('INSERT INTO categories VALUES (?,?)',cats)
                    count+=len(papers)
                    if count%500000==0:print(f'Filter index: {count:,} papers',flush=True)
                out.execute('CREATE INDEX filter_year ON papers(submitted_year,source_position)')
                out.execute('CREATE INDEX filter_category ON categories(category,doc_id)')
                stats={'papers':count,'year_min':out.execute('SELECT MIN(submitted_year) FROM papers').fetchone()[0],'year_max':out.execute('SELECT MAX(submitted_year) FROM papers').fetchone()[0],
                       'categories':[{'id':c,'documents':n} for c,n in out.execute('SELECT category,COUNT(*) FROM categories GROUP BY category ORDER BY category')]}
                if sig!=self.signature():raise RuntimeError('Canonical data changed during filter preparation.')
                out.executemany('INSERT INTO metadata VALUES (?,?)',[('signature',json.dumps(sig,sort_keys=True)),('options',json.dumps(stats))]);out.commit()
            except BaseException:
                out.close();source.close()
                if tmp.exists():tmp.unlink()
                raise
            else:out.close();source.close()
            os.replace(tmp,self.index_db);self._signature=sig;print(f'Filter index ready: {count:,} papers',flush=True)
    def options(self):
        if not self.ready():raise RuntimeError('Search filters are preparing.')
        with closing(sqlite3.connect(f'file:{self.index_db}?mode=ro',uri=True)) as con:return json.loads(con.execute("SELECT value FROM metadata WHERE key='options'").fetchone()[0])
    def positions(self,corpus,year_min,year_max,categories):
        clauses,params=sql_conditions('p',year_min,year_max,categories)
        if corpus=='ml_2012_plus':clauses.append('p.is_ml=1')
        sql='SELECT p.source_position FROM papers p'+(' WHERE '+' AND '.join(clauses) if clauses else '')
        with closing(sqlite3.connect(f'file:{self.index_db}?mode=ro',uri=True)) as con:
            for row in con.execute(sql,params):yield row[0]

def rank_by_date(items,metadata,sort='relevance',boost=False,strength=.15,half_life=5,now=None):
    now=now or datetime.now(timezone.utc)
    result=[]
    for rank,item in enumerate(items):
        entry=dict(item);timestamp=submission_time(metadata.get(item['doc_id'],{}).get('submitted_date'))
        if boost and sort=='relevance':
            age=max(0,(now.timestamp()-timestamp)/(365.25*86400)) if timestamp is not None else None
            freshness=2**(-age/half_life) if age is not None else 0
            entry.update(rrf_score=item['score'],recency_factor=1+strength*freshness,score=item['score']*(1+strength*freshness))
        result.append((entry,timestamp,rank))
    if sort in ('newest','oldest'):
        result.sort(key=lambda x:(x[1] is None,(-x[1] if sort=='newest' else x[1]) if x[1] is not None else 0,x[2]))
    elif boost:result.sort(key=lambda x:(-x[0]['score'],x[2]))
    return [r[0] for r in result]
