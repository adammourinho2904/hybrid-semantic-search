"""Re-encode saved paper texts on CPU to check the local checkpoint/pooling contract."""
import json,sys,time,argparse,math
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluation.dense_encoders import QueryEncoder,last_token_pool
from scripts.qwen_subset_support import document_text,json_write

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,default=ROOT/'datasets/qwen3_embeddings_ml_2012_plus')
    parser.add_argument('--report',type=Path,default=ROOT/'reports/qwen_encoder_alignment.json')
    args=parser.parse_args()
    torch.set_num_threads(4)
    encoder=QueryEncoder('qwen3');source=args.source
    settings=json.loads((source/'run_manifest.json').read_text())['settings']
    for key in ('model_id','model_revision','max_length','embedding_dim','pooling','normalization','document_format'):
        assert settings[key]==encoder.settings[key],f'Embedding contract mismatch: {key}'
    total=math.ceil(settings['canonical_papers']/settings['chunk_size'])
    samples=[]
    for index in np.linspace(1,total,min(6,total),dtype=int).tolist():
        rows=json.loads((source/f'chunk_{index:05d}.metadata.json').read_text());row=rows[0]
        started=time.perf_counter()
        with torch.inference_mode():
            batch=encoder.tokenizer([document_text(row)],padding=True,truncation=True,max_length=encoder.settings['max_length'],return_tensors='pt')
            hidden=encoder.model(**batch,use_cache=False).last_hidden_state
            fresh=torch.nn.functional.normalize(last_token_pool(hidden,batch['attention_mask']).float(),p=2,dim=1)[0].numpy()
        saved=np.load(source/f'chunk_{index:05d}.embeddings.npy',mmap_mode='r')[0].astype(np.float32)
        cosine=float(np.dot(fresh,saved)/(np.linalg.norm(fresh)*np.linalg.norm(saved)))
        assert cosine>.999,(index,row['doc_id'],cosine)
        samples.append(dict(chunk=index,doc_id=row['doc_id'],cosine=cosine,encoding_ms=(time.perf_counter()-started)*1000))
        print(samples[-1],flush=True)
    json_write(args.report,dict(status='passed',source=str(source),samples=samples,settings=settings,provenance=encoder.provenance))

if __name__=='__main__':main()
