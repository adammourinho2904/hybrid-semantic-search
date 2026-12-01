"""Download pinned optional reranker checkpoints; no dependency upgrades needed."""
from pathlib import Path
import argparse,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from evaluation.reranker import MODEL_SPECS
from huggingface_hub import snapshot_download
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('models',nargs='*',choices=list(MODEL_SPECS),default=['bge_base','minilm_l6']);a=p.parse_args()
    for name in a.models:
        s=MODEL_SPECS[name]
        path=snapshot_download(s['model_id'],revision=s['revision'],allow_patterns=['config.json','tokenizer*','special_tokens_map.json','sentencepiece.bpe.model','vocab.txt','model.safetensors'],max_workers=2)
        print(name,path)
