"""Prepare all canonical arXiv papers except the verified existing Qwen subset."""
from pathlib import Path
import hashlib,json,os,sqlite3,time
from email.utils import parsedate_to_datetime
from scripts.qwen_subset_support import canonical_row,settings_hash

REMAINING_PREPARATION_VERSION=1

def fingerprint_remaining_source(source, reference):
    source=Path(source)
    if not source.is_file():raise FileNotFoundError(f'Attach the original arXiv snapshot and set ARXIV_JSON_PATH: {source}')
    print(f'Fingerprinting {source.stat().st_size/1e9:.2f} GB; CPU/disk work, no GPUs yet.',flush=True)
    digest=hashlib.sha256();seen=0;tick=0
    with source.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):
            digest.update(block);seen+=len(block)
            if seen-tick>=512*1024*1024:
                print(f'Fingerprint read {seen/1e9:.2f} GB...',flush=True);tick=seen
    value=digest.hexdigest()
    if value!=reference['settings']['source_sha256']:
        raise ValueError('Different arXiv snapshot. Attach the SAME dataset version used for the existing 646,042 embeddings. No GPU encoding has started. Do not remove this check.')
    return value

def validate_remaining_summary(summary,reference):
    old=reference['settings']
    expected={'source_rows':old['source_rows'],
              'excluded_papers':old['canonical_papers'],
              'excluded_ordered_ids_sha256':old['ordered_ids_sha256'],
              'full_canonical_papers':reference['full_canonical_papers']}
    for key,value in expected.items():
        if summary.get(key)!=value:raise ValueError(f'Exclusion verification failed: {key}: {summary.get(key)!r} != {value!r}')
    if summary['canonical_papers']+summary['excluded_papers']!=summary['full_canonical_papers']:
        raise ValueError('Remaining + excluded does not equal the full canonical corpus.')

def prepare_remaining(source,source_hash,work_dir,reference):
    """Deduplicate before exclusion, then prove the exact old ordered ID set matches."""
    old=reference['settings']
    if reference['run_fingerprint']!=settings_hash(old):raise ValueError('Invalid exclusion reference fingerprint.')
    if source_hash!=old['source_sha256']:raise ValueError('Source identity differs from original Qwen run.')
    # canonical_row is the same eligibility implementation embedded in the original notebook.
    if old['categories']!=['cs.CV','cs.LG','cs.CL','cs.AI','cs.NE','cs.RO'] or old['first_submission_year_min']!=2012:
        raise ValueError('Unsupported original subset definition.')
    work_dir=Path(work_dir);work_dir.mkdir(parents=True,exist_ok=True)
    target=work_dir/f'remaining-{source_hash[:16]}-{reference["run_fingerprint"][:12]}.sqlite3'
    if target.exists():
        con=sqlite3.connect(target)
        try:meta=dict(con.execute('SELECT key,value FROM preparation'))
        finally:con.close()
        if meta['source_sha256']!=source_hash or int(meta['version'])!=REMAINING_PREPARATION_VERSION:
            raise ValueError('Cached preparation mismatch. Use a fresh WORK_DIR.')
        summary=json.loads(meta['summary']);validate_remaining_summary(summary,reference)
        print('Reusing verified local preparation:',target,flush=True)
        return target,summary
    temp=target.with_suffix('.building')
    if temp.exists():temp.unlink() # This helper's incomplete staging file, never embedding output.
    con=sqlite3.connect(temp);started=time.perf_counter();seen=0
    try:
        con.execute('PRAGMA journal_mode=OFF');con.execute('PRAGMA synchronous=OFF')
        con.execute('CREATE TABLE papers(doc_id TEXT PRIMARY KEY,source_position INTEGER,title TEXT,abstract TEXT,authors TEXT,categories TEXT,submitted_date TEXT,submitted_year INTEGER,update_date TEXT)')
        con.execute('CREATE TABLE excluded(doc_id TEXT PRIMARY KEY)')
        con.execute('CREATE TABLE preparation(key TEXT PRIMARY KEY,value TEXT)')
        print('Building canonical remainder on CPU. Progress every 100,000 source records.',flush=True)
        clean=lambda value:' '.join(str(value or '').split())
        with Path(source).open('rb') as f:
            for position,line in enumerate(f):
                if not line.strip():continue
                data=json.loads(line);pid=str(data['id'])
                old_row=canonical_row(data,position)
                if old_row is not None:
                    row=old_row;con.execute('INSERT OR REPLACE INTO excluded VALUES (?)',(pid,))
                else:
                    created=data['versions'][0]['created']
                    row=(pid,position,clean(data.get('title')),clean(data.get('abstract')),data.get('authors',''),json.dumps(data.get('categories','').split()),created,parsedate_to_datetime(created).year,data.get('update_date',''))
                    con.execute('DELETE FROM excluded WHERE doc_id=?',(pid,))
                con.execute('INSERT OR REPLACE INTO papers VALUES (?,?,?,?,?,?,?,?,?)',row)
                seen+=1
                if seen%100_000==0:
                    con.commit();elapsed=time.perf_counter()-started
                    print(f'Scanned {seen:,}/{old["source_rows"]:,} records in {elapsed:.0f}s; CPU preparation, not encoding.',flush=True)
        con.execute('CREATE UNIQUE INDEX source_order ON papers(source_position)')
        full_count=con.execute('SELECT COUNT(*) FROM papers').fetchone()[0]
        excluded_hash=hashlib.sha256();excluded_count=0
        for pid,pos in con.execute('SELECT p.doc_id,p.source_position FROM papers p JOIN excluded e USING(doc_id) ORDER BY p.source_position'):
            excluded_hash.update(f'{pos}\t{pid}\n'.encode());excluded_count+=1
        summary={'source_rows':seen,'full_canonical_papers':full_count,'excluded_papers':excluded_count,'excluded_ordered_ids_sha256':excluded_hash.hexdigest(),'canonical_papers':full_count-excluded_count}
        validate_remaining_summary(summary,reference)
        con.execute('DELETE FROM papers WHERE doc_id IN (SELECT doc_id FROM excluded)')
        assert con.execute('SELECT COUNT(*) FROM papers p JOIN excluded e USING(doc_id)').fetchone()[0]==0
        order_hash=hashlib.sha256()
        for pid,pos in con.execute('SELECT doc_id,source_position FROM papers ORDER BY source_position'):
            order_hash.update(f'{pos}\t{pid}\n'.encode())
        summary['ordered_ids_sha256']=order_hash.hexdigest()
        con.execute('DROP TABLE excluded')
        con.executemany('INSERT INTO preparation VALUES (?,?)',[
            ('source_sha256',source_hash),('version',str(REMAINING_PREPARATION_VERSION)),('summary',json.dumps(summary))])
        con.commit()
    finally:con.close()
    os.replace(temp,target)
    print(f'Verified: {full_count:,} total = {excluded_count:,} already embedded + {summary["canonical_papers"]:,} remaining.',flush=True)
    return target,summary
