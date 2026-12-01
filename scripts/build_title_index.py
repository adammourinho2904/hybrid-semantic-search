"""Build the exact-title sidecar without starting Qdrant or loading any model."""
from pathlib import Path
import sys,time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluation.title_lookup import TitleLookup
if __name__=='__main__':
    started=time.perf_counter()
    lookup=TitleLookup(ROOT/'datasets/papers.sqlite3',ROOT/'datasets/title_lookup.sqlite3')
    lookup.build()
    print(f'Completed in {time.perf_counter()-started:.1f}s')
    for query in ['Attention Is All You Need','"attention is all you need"','Language Models are Few-Shot Learners']:
        tick=time.perf_counter();print(query,lookup.lookup(query),f'{(time.perf_counter()-tick)*1000:.2f} ms')
