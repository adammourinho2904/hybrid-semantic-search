"""Build the local author index from structured source names, without loading models."""
from pathlib import Path
import sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from evaluation.author_lookup import AuthorLookup
if __name__=='__main__':
    tick=time.perf_counter()
    lookup=AuthorLookup(ROOT/'datasets/papers.sqlite3',ROOT/'datasets/arxiv-metadata-oai-snapshot.json',ROOT/'datasets/author_lookup.sqlite3')
    lookup.build();print(f'Completed in {time.perf_counter()-tick:.1f}s',flush=True)
    for q in ['Ashish Vaswani','Vaswani','Yoshua Bengio','Geoffrey Hinton']:
        start=time.perf_counter();print(q,lookup.lookup(q,limit=3),f'{(time.perf_counter()-start)*1000:.1f} ms',flush=True)
