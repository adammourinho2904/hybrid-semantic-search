"""Standalone CPU helpers embedded directly in the Qwen Colab/Kaggle notebook.

This module does not load a model, call the search API, or modify existing indexes.
"""
from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sqlite3
from email.utils import parsedate_to_datetime
import numpy as np

CATEGORIES = ('cs.CV', 'cs.LG', 'cs.CL', 'cs.AI', 'cs.NE', 'cs.RO')
START_YEAR = 2012
PREPARATION_VERSION = 1

def json_write(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write('\n')
    os.replace(temp, path)

def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def stage_source(source, work_dir):
    """Copy to fast runtime disk while fingerprinting the exact input snapshot."""
    source, work_dir = Path(source), Path(work_dir)
    if not source.is_file():
        raise FileNotFoundError(f'Configure ARXIV_JSON_PATH: missing {source}')
    work_dir.mkdir(parents=True, exist_ok=True)
    target = work_dir / 'arxiv-source.jsonl'
    if source.resolve() == target.resolve():
        return target, sha256_file(source)
    temp = target.with_suffix('.copying')
    h = hashlib.sha256()
    with source.open('rb') as src, temp.open('wb') as dst:
        for block in iter(lambda: src.read(8 * 1024 * 1024), b''):
            h.update(block)
            dst.write(block)
    os.replace(temp, target)
    return target, h.hexdigest()

def document_text(row):
    return f'Title: {row["title"]}\nAbstract: {row["abstract"]}'

def canonical_row(data, position):
    """GitHub category/year/ID rules; publication means first arXiv submission."""
    pid = str(data['id'])
    categories = data.get('categories', '').split()
    # This matches searchthearxiv's has_valid_id property.
    if pid.isupper() or pid.islower():
        return None
    if not {c.lower() for c in categories}.intersection(c.lower() for c in CATEGORIES):
        return None
    created = data['versions'][0]['created']
    year = parsedate_to_datetime(created).year
    if year < START_YEAR:
        return None
    clean = lambda s: ' '.join(str(s or '').split())
    return (pid, position, clean(data['title']), clean(data['abstract']),
            data.get('authors', ''), json.dumps(categories), created, year,
            data.get('update_date', ''))

def prepare_subset(source, source_hash, work_dir):
    """Keep final source occurrence per ID, including when eligibility changes."""
    target = Path(work_dir) / f'ml-subset-{source_hash[:16]}.sqlite3'
    if target.exists():
        con = sqlite3.connect(target)
        try:
            meta = dict(con.execute('SELECT key,value FROM preparation'))
        finally:
            con.close()
        if meta['source_sha256'] != source_hash or int(meta['version']) != PREPARATION_VERSION:
            raise RuntimeError('Cached subset identity mismatch; use a fresh WORK_DIR.')
        return target, json.loads(meta['summary'])
    temp = target.with_suffix('.building')
    if temp.exists():
        temp.unlink()  # Only this helper's incomplete local staging database.
    con = sqlite3.connect(temp)
    try:
        con.execute('PRAGMA journal_mode=OFF')
        con.execute('PRAGMA synchronous=OFF')
        con.execute('CREATE TABLE papers(doc_id TEXT PRIMARY KEY,source_position INTEGER,title TEXT,abstract TEXT,authors TEXT,categories TEXT,submitted_date TEXT,submitted_year INTEGER,update_date TEXT)')
        con.execute('CREATE TABLE preparation(key TEXT PRIMARY KEY,value TEXT)')
        seen_rows = 0
        with Path(source).open('rb') as f:
            for position, line in enumerate(f):
                if not line.strip():
                    continue
                data = json.loads(line)
                row = canonical_row(data, position)
                if row is None:
                    con.execute('DELETE FROM papers WHERE doc_id=?', (str(data['id']),))
                else:
                    con.execute('INSERT OR REPLACE INTO papers VALUES (?,?,?,?,?,?,?,?,?)', row)
                seen_rows += 1
                if seen_rows % 250_000 == 0:
                    con.commit()
                    print(f'Scanned {seen_rows:,} source rows...', flush=True)
        con.execute('CREATE UNIQUE INDEX source_order ON papers(source_position)')
        count = con.execute('SELECT COUNT(*) FROM papers').fetchone()[0]
        if not count:
            raise RuntimeError('The configured snapshot contains no eligible papers.')
        order_hash = hashlib.sha256()
        for pid, pos in con.execute('SELECT doc_id,source_position FROM papers ORDER BY source_position'):
            order_hash.update(f'{pos}\t{pid}\n'.encode())
        summary = dict(source_rows=seen_rows, canonical_papers=count,
                       ordered_ids_sha256=order_hash.hexdigest())
        con.executemany('INSERT INTO preparation VALUES (?,?)', [
            ('source_sha256', source_hash), ('version', str(PREPARATION_VERSION)),
            ('summary', json.dumps(summary)),
        ])
        con.commit()
    finally:
        con.close()
    os.replace(temp, target)
    return target, summary

def load_chunk(db, chunk_index, chunk_size):
    if chunk_index < 1 or chunk_size < 1:
        raise ValueError('Chunk indices are 1-based; chunk_size must be positive.')
    con = sqlite3.connect(f'file:{Path(db)}?mode=ro', uri=True)
    con.row_factory = sqlite3.Row
    try:
        rows = con.execute('SELECT * FROM papers ORDER BY source_position LIMIT ? OFFSET ?',
                           (chunk_size, (chunk_index - 1) * chunk_size)).fetchall()
        output = []
        for row in rows:
            paper = dict(row)
            paper['categories'] = json.loads(paper['categories'])
            paper['embedding_text_sha256'] = hashlib.sha256(document_text(paper).encode()).hexdigest()
            output.append(paper)
        return output
    finally:
        con.close()

def settings_hash(settings):
    return hashlib.sha256(json.dumps(settings, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def initialize_output(output_dir, settings):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / 'run_manifest.json'
    if path.exists():
        existing = json.loads(path.read_text())
        if existing['settings'] != settings or existing['run_fingerprint'] != settings_hash(settings):
            raise RuntimeError('Output contains a different source/model/configuration. Keep it and choose another OUTPUT_DIR.')
    else:
        if list(output_dir.glob('chunk_*')):
            raise RuntimeError('Chunk files exist without a run manifest. Choose a fresh OUTPUT_DIR.')
        json_write(path, dict(settings=settings, run_fingerprint=settings_hash(settings)))

def chunk_paths(output_dir, index):
    prefix = f'chunk_{index:05d}'
    output_dir = Path(output_dir)
    return {name: output_dir / (prefix + suffix) for name, suffix in [
        ('embeddings', '.embeddings.npy'), ('ids', '.ids.json'),
        ('metadata', '.metadata.json'), ('manifest', '.manifest.json')
    ]}

def validate_vectors(array, rows, dim):
    if array.shape != (rows, dim) or array.dtype != np.float16:
        raise ValueError(f'Wrong saved array shape/dtype: {array.shape}, {array.dtype}')
    if not np.isfinite(array).all():
        raise ValueError('Nonfinite embeddings.')
    norms = np.linalg.norm(array.astype(np.float32), axis=1)
    if not np.all((norms > .995) & (norms < 1.005)):
        raise ValueError('Saved vectors are not unit-normalized within float16 tolerance.')
    return dict(norm_min=float(norms.min()), norm_max=float(norms.max()))

def verify_chunk(output_dir, index, settings, expected_ids=None):
    paths = chunk_paths(output_dir, index)
    if not paths['manifest'].exists():
        return None  # No completion marker: not a completed chunk.
    record = json.loads(paths['manifest'].read_text())
    if record['run_fingerprint'] != settings_hash(settings) or record['chunk_index'] != index:
        raise RuntimeError(f'Chunk {index}: source/model/settings mismatch.')
    for name in ('embeddings', 'ids', 'metadata'):
        info = record['files'][name]
        if info['name'] != paths[name].name or sha256_file(paths[name]) != info['sha256']:
            raise RuntimeError(f'Chunk {index}: {name} checksum mismatch; preserve it for investigation.')
    ids = json.loads(paths['ids'].read_text())
    metadata = json.loads(paths['metadata'].read_text())
    if len(ids) != record['rows'] or len(ids) != len(set(ids)) or [p['doc_id'] for p in metadata] != ids:
        raise RuntimeError(f'Chunk {index}: duplicate IDs or metadata alignment mismatch.')
    if expected_ids is not None and ids != expected_ids:
        raise RuntimeError(f'Chunk {index}: IDs differ from the canonical source slice.')
    array = np.load(paths['embeddings'], mmap_mode='r', allow_pickle=False)
    validate_vectors(array, len(ids), settings['embedding_dim'])
    return record

def save_chunk(output_dir, index, settings, rows, embeddings, runtime):
    paths = chunk_paths(output_dir, index)
    ids = [p['doc_id'] for p in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate IDs in prepared chunk.')
    array = np.asarray(embeddings, dtype=np.float16)
    stats = validate_vectors(array, len(rows), settings['embedding_dim'])
    temp = paths['embeddings'].with_suffix('.npy.tmp')
    with temp.open('wb') as f:
        np.save(f, array, allow_pickle=False)
    os.replace(temp, paths['embeddings'])
    json_write(paths['ids'], ids)
    json_write(paths['metadata'], rows)
    record = dict(chunk_index=index, rows=len(ids), first_id=ids[0], last_id=ids[-1],
                  run_fingerprint=settings_hash(settings), runtime=runtime, **stats)
    record['files'] = {name: dict(name=paths[name].name, sha256=sha256_file(paths[name]))
                       for name in ('embeddings', 'ids', 'metadata')}
    # Written last; files without this marker are regenerated after interruption.
    json_write(paths['manifest'], record)
    verify_chunk(output_dir, index, settings, ids)
    return record

def import_completed_chunk(resume_dir, output_dir, index, settings, expected_ids):
    if not resume_dir:
        return None
    src, dst = Path(resume_dir), Path(output_dir)
    if src.resolve() == dst.resolve():
        return None
    marker = chunk_paths(src, index)['manifest']
    if not marker.exists():
        return None
    record = verify_chunk(src, index, settings, expected_ids)
    for name in ('embeddings', 'ids', 'metadata', 'manifest'):
        source = chunk_paths(src, index)[name]
        target = chunk_paths(dst, index)[name]
        temp = target.with_name(target.name + '.tmp')
        shutil.copyfile(source, temp)
        os.replace(temp, target)
    verify_chunk(dst, index, settings, expected_ids)
    return record
