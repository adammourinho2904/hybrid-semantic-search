"""Indexed author discovery with verification against individual parsed author names."""
from pathlib import Path
from contextlib import closing
from email.utils import parsedate_to_datetime
import json,os,sqlite3,threading,unicodedata
from .title_lookup import normalize_title
from .corpus import ML_CATEGORIES

VERSION=1

def normalize_author(text):
    text=''.join(c for c in unicodedata.normalize('NFKD',text) if unicodedata.category(c)!='Mn')
    return normalize_title(text)

def parsed_names(record):
    result=[]
    for parts in record.get('authors_parsed') or []:
        if not isinstance(parts,list) or not parts:continue
        family=str(parts[0] or '')
        given=str(parts[1] or '') if len(parts)>1 else ''
        suffix=str(parts[2] or '') if len(parts)>2 else ''
        name=' '.join(f'{given} {family} {suffix}'.split())
        if name and name not in result:result.append(name)
    return result

def name_matches(query,name):
    wanted=normalize_author(query).split();actual=normalize_author(name).split()
    if not wanted:return False
    # A query must match ONE person's name, never words spread across coauthors.
    return all(any(word==token or (len(word)==1 and token.startswith(word)) for token in actual) for word in wanted)

class AuthorLookup:
    def __init__(self,papers_db,source_json,index_db):
        self.papers_db=Path(papers_db);self.source_json=Path(source_json);self.index_db=Path(index_db)
        self.lock=threading.Lock();self._signature=None
    def signature(self):
        result={'version':VERSION}
        for label,path in [('papers',self.papers_db),('source',self.source_json)]:
            stat=path.stat();result[label]={'path':str(path.resolve()),'size':stat.st_size,'mtime_ns':stat.st_mtime_ns}
        return result
    def ready(self):
        if not self.index_db.exists():return False
        try:
            signature=self.signature()
            if signature==self._signature:return True
            with closing(sqlite3.connect(f'file:{self.index_db}?mode=ro',uri=True)) as con:
                stored=json.loads(con.execute("SELECT value FROM metadata WHERE key='signature'").fetchone()[0])
            if stored!=signature:return False
            self._signature=signature;return True
        except (OSError,sqlite3.Error,ValueError,TypeError):return False
    def build(self):
        with self.lock:
            if self.ready():return
            signature=self.signature();self.index_db.parent.mkdir(parents=True,exist_ok=True)
            temp=self.index_db.with_name(self.index_db.name+f'.{os.getpid()}.building')
            if temp.exists():temp.unlink()
            con=sqlite3.connect(temp,uri=True)
            try:
                con.execute('PRAGMA journal_mode=OFF');con.execute('PRAGMA synchronous=OFF')
                con.execute('CREATE TABLE papers(rowid INTEGER PRIMARY KEY,doc_id TEXT UNIQUE,names_json TEXT,search_names TEXT,is_ml INTEGER,submitted_year INTEGER,source_position INTEGER)')
                con.execute('CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT)')
                rows=[];seen=0
                with self.source_json.open() as source:
                    for position,line in enumerate(source):
                        if not line.strip():continue
                        p=json.loads(line);names=parsed_names(p)
                        date=(p.get('versions') or [{}])[0].get('created')
                        try:year=parsedate_to_datetime(date).year if date else 0
                        except (ValueError,TypeError):year=0
                        cats=set(p.get('categories','').split())
                        rows.append((str(p['id']),json.dumps(names,ensure_ascii=False),' '.join(normalize_author(n) for n in names),int(year>=2012 and bool(cats&set(ML_CATEGORIES))),year,position));seen+=1
                        if len(rows)>=10000:
                            con.executemany('INSERT OR REPLACE INTO papers(doc_id,names_json,search_names,is_ml,submitted_year,source_position) VALUES (?,?,?,?,?,?)',rows);rows.clear()
                        if seen%500000==0:print(f'Author index: {seen:,} source records',flush=True)
                if rows:con.executemany('INSERT OR REPLACE INTO papers(doc_id,names_json,search_names,is_ml,submitted_year,source_position) VALUES (?,?,?,?,?,?)',rows)
                con.execute('ATTACH DATABASE ? AS canonical',(f'file:{self.papers_db}?mode=ro',))
                count=con.execute('SELECT COUNT(*) FROM papers').fetchone()[0]
                canonical=con.execute('SELECT COUNT(*) FROM canonical.papers').fetchone()[0]
                mismatch=con.execute('SELECT 1 FROM papers p LEFT JOIN canonical.papers c ON p.doc_id=c.doc_id WHERE c.doc_id IS NULL OR p.source_position != c.source_position LIMIT 1').fetchone()
                if count!=canonical or mismatch:raise RuntimeError('Author snapshot does not match canonical metadata.')
                print('Building author full-text index…',flush=True)
                con.execute("CREATE VIRTUAL TABLE author_fts USING fts5(search_names,content='papers',content_rowid='rowid',tokenize='unicode61 remove_diacritics 0')")
                con.execute("INSERT INTO author_fts(author_fts) VALUES ('rebuild')")
                if signature!=self.signature():raise RuntimeError('Source changed during author index preparation.')
                missing=con.execute("SELECT COUNT(*) FROM papers WHERE names_json='[]'").fetchone()[0]
                con.executemany('INSERT INTO metadata VALUES (?,?)',[('signature',json.dumps(signature,sort_keys=True)),('papers',str(count)),('without_parsed_names',str(missing))])
                con.commit()
            except BaseException:
                con.close()
                if temp.exists():temp.unlink()
                raise
            else:con.close()
            os.replace(temp,self.index_db);self._signature=signature
            print(f'Author index ready: {count:,} canonical papers; {missing:,} without parsed author names',flush=True)
    def lookup(self,query,corpus='all',limit=10,**options):
        if corpus not in ('all','ml_2012_plus'):raise ValueError('Unknown corpus')
        words=normalize_author(query).split()
        if not words or len(words)>8 or not any(len(w)>=2 for w in words) or not self.ready():return []
        expression=' AND '.join('"'+w+'"'+('*' if len(w)==1 else '') for w in words)
        sql='SELECT p.doc_id,p.names_json FROM author_fts JOIN papers p ON p.rowid=author_fts.rowid'+(' JOIN filters.papers f ON f.doc_id=p.doc_id' if options else '')+' WHERE author_fts MATCH ?'
        params=[expression]
        if options:
            from .search_options import sql_conditions
            clauses,values=sql_conditions('f',options.get('year_min'),options.get('year_max'),options.get('categories',()),'filters.')
            for clause in clauses:sql+=' AND '+clause
            params.extend(values)
        if corpus=='ml_2012_plus':sql+=' AND p.is_ml=1'
        sort=options.get('sort','relevance')
        sql+=(' ORDER BY f.submitted_ts IS NULL,f.submitted_ts '+('ASC' if sort=='oldest' else 'DESC')+',p.doc_id DESC' if sort!='relevance' else ' ORDER BY p.submitted_year DESC,p.doc_id DESC')+' LIMIT 1000'
        result=[]
        with closing(sqlite3.connect(f'file:{self.index_db}?mode=ro',uri=True)) as con:
            if options:con.execute('ATTACH DATABASE ? AS filters',(f"file:{options['filter_db']}?mode=ro",))
            for pid,names_json in con.execute(sql,params):
                matches=[name for name in json.loads(names_json) if name_matches(query,name)]
                if matches:result.append({'doc_id':pid,'matched_authors':matches,'match_type':'author_name'})
                if len(result)>=limit:break
        return result
