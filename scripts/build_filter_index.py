from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from evaluation.search_options import FilterIndex
if __name__=='__main__':
    index=FilterIndex(ROOT/'datasets/papers.sqlite3',ROOT/'datasets/search_filters.sqlite3');index.build()
    options=index.options();print({k:v for k,v in options.items() if k!='categories'});print(len(options['categories']),'categories')
