"""Read-only sample check: reproduce document embeddings and compare saved vectors.
Does not load BM25, alter the API, or modify any embeddings/Qdrant points.
"""
import json
import sqlite3
from pathlib import Path
import datetime as dt
import numpy as np
import torch
from transformers import AutoTokenizer
from adapters import AutoAdapterModel

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/specter_alignment_diagnostic.json'
torch.set_num_threads(4)
con=sqlite3.connect(f'file:{ROOT / "datasets/papers.sqlite3"}?mode=ro',uri=True)
con.row_factory=sqlite3.Row
papers=[]
for chunk in [0,8,16,24,25,30,35,36,45,55,56,60,64]:
 row=con.execute('SELECT doc_id,title,abstract,chunk_idx,vector_row FROM papers WHERE chunk_idx=? ORDER BY vector_row LIMIT 1 OFFSET 100',(chunk,)).fetchone()
 papers.append(dict(row))
for pid in ['1706.03762','1810.04805']:
 papers.append(dict(con.execute('SELECT doc_id,title,abstract,chunk_idx,vector_row FROM papers WHERE doc_id=?',(pid,)).fetchone()))
con.close()
print('Loading document encoder for 15-paper reproduction check.',flush=True)
tokenizer=AutoTokenizer.from_pretrained('allenai/specter2_base')
model=AutoAdapterModel.from_pretrained('allenai/specter2_base')
model.load_adapter('allenai/specter2',source='hf',set_active=True)
model.eval()
result=dict(timestamp=dt.datetime.now(dt.timezone.utc).isoformat(),base='allenai/specter2_base',base_revision=getattr(model.config,'_commit_hash',None),document_adapter='allenai/specter2',active_adapters=str(model.active_adapters),pooling='CLS',input_format='title [SEP] abstract',precision='CPU float32 inference, compare with saved float16',samples=[])
for paper in papers:
 text=paper['title']+' [SEP] '+paper['abstract']
 with torch.inference_mode():
  inputs=tokenizer([text],padding=True,truncation=True,max_length=512,return_tensors='pt')
  fresh=torch.nn.functional.normalize(model(**inputs).last_hidden_state[:,0,:],p=2,dim=1)[0].numpy()
 path=ROOT/'datasets/specter_embeddings'/f'specter2_embeddings_chunk_{paper["chunk_idx"]:02d}.npy'
 old=np.asarray(np.load(path,mmap_mode='r')[paper['vector_row']],dtype=np.float32)
 cosine=float(np.dot(fresh,old)/(np.linalg.norm(fresh)*np.linalg.norm(old)))
 row=dict(doc_id=paper['doc_id'],chunk=paper['chunk_idx'],row=paper['vector_row'],cosine_fresh_vs_saved=cosine,max_abs_difference=float(np.max(np.abs(fresh-old))))
 result['samples'].append(row);print(row,flush=True)
 OUT.write_text(json.dumps(result,indent=2)+'\n')
result['min_cosine']=min(r['cosine_fresh_vs_saved'] for r in result['samples'])
result['all_samples_agree_at_0_999']=result['min_cosine']>=.999
result['caveat']='Sample reproduction with current cached base and current document adapter. Does not prove provenance of every paper or checkpoint revision.'
OUT.write_text(json.dumps(result,indent=2)+'\n')
print(OUT,flush=True)
