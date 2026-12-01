"""Indexed, normalized exact-title lookup, separate from relevance rankings."""
from pathlib import Path
from contextlib import closing
from email.utils import parsedate_to_datetime
import json, os, sqlite3, threading, unicodedata
from .corpus import ML_CATEGORIES

NORMALIZATION_VERSION = 1

def normalize_title(text):
    """Ignore case, compatibility variants, punctuation and whitespace; keep all words."""
    text = unicodedata.normalize('NFKC', text).casefold()
    return ' '.join(''.join(c if c.isalnum() else ' ' for c in text).split())

class TitleLookup:
    def __init__(self, papers_db, index_db):
        self.papers_db = Path(papers_db)
        self.index_db = Path(index_db)
        self.lock = threading.Lock()
        self._verified_signature = None

    def signature(self):
        stat = self.papers_db.stat()
        return {'source': str(self.papers_db.resolve()), 'size': stat.st_size,
                'mtime_ns': stat.st_mtime_ns, 'normalization_version': NORMALIZATION_VERSION}

    def ready(self):
        if not self.index_db.exists(): return False
        signature = self.signature()
        if self._verified_signature == signature: return True
        try:
            with closing(sqlite3.connect(f'file:{self.index_db}?mode=ro', uri=True)) as con:
                stored = json.loads(con.execute('SELECT value FROM metadata WHERE key=?', ('source_signature',)).fetchone()[0])
            if stored != signature: return False
            self._verified_signature = signature
            return True
        except (sqlite3.Error, TypeError, ValueError): return False

    def build(self):
        """Build a sidecar index atomically; never edit the canonical paper database."""
        with self.lock:
            if self.ready(): return
            signature = self.signature()
            self.index_db.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.index_db.with_name(self.index_db.name + f'.{os.getpid()}.building')
            if temporary.exists(): temporary.unlink()
            source = sqlite3.connect(f'file:{self.papers_db}?mode=ro', uri=True)
            target = sqlite3.connect(temporary)
            try:
                target.execute('PRAGMA journal_mode=OFF')
                target.execute('PRAGMA synchronous=OFF')
                target.execute('CREATE TABLE titles(normalized_title TEXT NOT NULL,doc_id TEXT PRIMARY KEY,is_ml INTEGER NOT NULL)')
                target.execute('CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT)')
                cursor = source.execute('SELECT doc_id,title,categories,submitted_date FROM papers')
                count = 0
                while rows := cursor.fetchmany(10000):
                    prepared = []
                    for pid,title,categories,date in rows:
                        cats = json.loads(categories or '[]')
                        try: year = parsedate_to_datetime(date).year if date else 0
                        except (ValueError,TypeError): year = 0
                        prepared.append((normalize_title(title),pid,int(year >= 2012 and bool(set(cats) & set(ML_CATEGORIES)))))
                    target.executemany('INSERT INTO titles VALUES (?,?,?)',prepared)
                    count += len(prepared)
                    if count % 500000 == 0: print(f'Title index: {count:,} papers',flush=True)
                target.execute('CREATE INDEX title_exact ON titles(normalized_title,is_ml,doc_id)')
                if self.signature() != signature: raise RuntimeError('Paper database changed while building title index; retry.')
                target.executemany('INSERT INTO metadata VALUES (?,?)', [
                    ('source_signature',json.dumps(signature,sort_keys=True)),('papers',str(count))])
                target.commit()
            except BaseException:
                target.close(); source.close()
                if temporary.exists(): temporary.unlink()
                raise
            else:
                target.close(); source.close()
            os.replace(temporary,self.index_db)
            self._verified_signature = signature
            print(f'Title index ready: {count:,} papers',flush=True)

    def lookup(self, query, corpus='all', limit=10, **options):
        if corpus not in ('all','ml_2012_plus'): raise ValueError('Unknown corpus')
        key = normalize_title(query)
        if not key or not self.ready(): return []
        sql = 'SELECT t.doc_id FROM titles t'+(' JOIN filters.papers f ON f.doc_id=t.doc_id' if options else '')+' WHERE normalized_title=?'
        params=[key]
        if options:
            from .search_options import sql_conditions
            clauses,values=sql_conditions('f',options.get('year_min'),options.get('year_max'),options.get('categories',()),'filters.')
            for clause in clauses:sql+=' AND '+clause
            params.extend(values)
        if corpus == 'ml_2012_plus': sql += ' AND t.is_ml=1'
        sort=options.get('sort','relevance')
        sql += (' ORDER BY f.submitted_ts IS NULL,f.submitted_ts '+('DESC' if sort=='newest' else 'ASC')+',t.doc_id' if sort!='relevance' else ' ORDER BY t.doc_id')+' LIMIT ?'
        params.append(limit)
        with closing(sqlite3.connect(f'file:{self.index_db}?mode=ro',uri=True)) as con:
            if options:con.execute('ATTACH DATABASE ? AS filters',(f"file:{options['filter_db']}?mode=ro",))
            return [r[0] for r in con.execute(sql,params)]
