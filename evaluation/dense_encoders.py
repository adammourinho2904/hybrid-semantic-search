"""CPU query encoders with explicit, collection-specific document contracts."""
from pathlib import Path
import hashlib,json,re

ROOT=Path(__file__).resolve().parents[1]
COLLECTIONS={'specter2':'arxiv_specter2_full','qwen3':'arxiv_qwen3_ml_2012_plus'}
FULL_QWEN_COLLECTION='arxiv_qwen3_full'

def full_qwen_available():
    """Only route to the full collection after its upload and stored-vector audit passed."""
    path=ROOT/'reports/qwen_full_ingestion.json'
    if not path.exists():return False
    try:
        report=json.loads(path.read_text());old=qwen_settings()
        runs=report['runs'];new=runs['remaining']['settings']
        digest=lambda obj:hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        if report['status']!='ingested_and_verified' or report['collection']!=FULL_QWEN_COLLECTION or report['points_count']!=3215242:return False
        if report['run_fingerprint']!=digest({k:runs[k]['run_fingerprint'] for k in ('ml_subset','remaining')}):return False
        for run in runs.values():
            if run['run_fingerprint']!=digest(run['settings']):return False
        if runs['ml_subset']['settings']!=old or new['excluded_run_fingerprint']!=runs['ml_subset']['run_fingerprint']:return False
        for key in ('model_id','model_revision','embedding_dim','document_format','max_length','pooling','normalization','inference_dtype','save_dtype','attention','query_instruction','query_format','source_sha256'):
            if new[key]!=old[key]:return False
        if new['canonical_papers']+old['canonical_papers']!=report['points_count']:return False
        for name,folder in [('ml_subset','qwen3_embeddings_ml_2012_plus'),('remaining','qwen_full')]:
            if hashlib.sha256((ROOT/'datasets'/folder/'run_manifest.json').read_bytes()).hexdigest()!=report['source_manifest_hashes'][name]:return False
        return True
    except (OSError,KeyError,ValueError,TypeError,RuntimeError):return False

def dense_collection(name):
    return FULL_QWEN_COLLECTION if name=='qwen3' and full_qwen_available() else COLLECTIONS[name]

def qwen_settings():
    report_path=ROOT/'reports/qwen_ingestion.json'
    if not report_path.exists():raise RuntimeError('Qwen ingestion is not complete yet.')
    report=json.loads(report_path.read_text())
    manifest=json.loads((ROOT/'datasets/qwen3_embeddings_ml_2012_plus/run_manifest.json').read_text())
    settings=manifest['settings']
    fingerprint=hashlib.sha256(json.dumps(settings,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if report.get('status')!='ingested_and_verified' or report['run_fingerprint']!=fingerprint or manifest['run_fingerprint']!=fingerprint or report['settings']!=settings:
        raise RuntimeError('Qwen ingestion and embedding manifests do not match.')
    if settings['model_id']!='Qwen/Qwen3-Embedding-0.6B' or not re.fullmatch('[0-9a-f]{40}',settings['model_revision']):
        raise RuntimeError('Unexpected Qwen checkpoint.')
    if settings['embedding_dim']!=1024 or settings['pooling']!='last non-padding token' or settings['normalization']!='L2 in float32':
        raise RuntimeError('Unsupported Qwen encoding contract.')
    if settings['query_format']!='Instruct: {instruction}\nQuery:{original_query}':
        raise RuntimeError('Unsupported Qwen query format.')
    return settings

def last_token_pool(hidden,mask):
    import torch
    if bool(torch.all(mask[:,-1]==1)):return hidden[:,-1]
    return hidden[torch.arange(hidden.shape[0],device=hidden.device),mask.sum(dim=1)-1]

class QueryEncoder:
    def __init__(self,name):
        import torch
        from transformers import AutoTokenizer,AutoModel
        self.name=name
        if name=='qwen3':
            self.settings=qwen_settings()
            s=self.settings
            self.tokenizer=AutoTokenizer.from_pretrained(s['model_id'],revision=s['model_revision'],padding_side='left',local_files_only=True)
            self.model=AutoModel.from_pretrained(s['model_id'],revision=s['model_revision'],torch_dtype=torch.float32,attn_implementation='sdpa',local_files_only=True).eval()
            self.model.config.use_cache=False
            self.provenance={'base':s['model_id'],'base_revision':s['model_revision'],'query_adapter':None,
                'query_instruction':s['query_instruction'],'query_format':s['query_format'],
                'max_length':s['max_length'],'pooling':s['pooling'],'inference_dtype':'float32',
                'document_inference_dtype':s['inference_dtype'],'document_save_dtype':s['save_dtype']}
        elif name=='specter2':
            from adapters import AutoAdapterModel
            self.tokenizer=AutoTokenizer.from_pretrained('allenai/specter2_base',local_files_only=True)
            self.model=AutoAdapterModel.from_pretrained('allenai/specter2_base',local_files_only=True)
            self.model.load_adapter('allenai/specter2_adhoc_query',source='hf',set_active=True)
            self.model.eval()
            self.provenance={'base':'allenai/specter2_base','query_adapter':'allenai/specter2_adhoc_query','base_revision':getattr(self.model.config,'_commit_hash',None)}
        else:raise ValueError('Unknown dense encoder')

    def encode(self,query):
        import torch
        with torch.inference_mode():
            if self.name=='qwen3':
                s=self.settings
                text=s['query_format'].format(instruction=s['query_instruction'],original_query=query)
                batch=self.tokenizer([text],padding=True,truncation=True,max_length=s['max_length'],return_tensors='pt')
                output=self.model(**batch,use_cache=False)
                pooled=last_token_pool(output.last_hidden_state,batch['attention_mask']).float()
            else:
                batch=self.tokenizer([query],padding=True,truncation=True,max_length=512,return_tensors='pt',return_token_type_ids=False)
                pooled=self.model(**batch).last_hidden_state[:,0,:]
            return torch.nn.functional.normalize(pooled,p=2,dim=1)[0].numpy()
