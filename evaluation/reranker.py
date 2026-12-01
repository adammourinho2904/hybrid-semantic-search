"""Optional local cross-encoder reranking of a bounded candidate pool."""
MODEL_SPECS = {
    'bge_base': {'model_id':'BAAI/bge-reranker-base','revision':'2cfc18c9415c912f9d8155881c133215df768a70'},
    'minilm_l6': {'model_id':'cross-encoder/ms-marco-MiniLM-L6-v2','revision':'233902d25c440f23af6f7d6e94d2946bac0bee0a'},
    'tinybert_l2': {'model_id':'cross-encoder/ms-marco-TinyBERT-L2-v2','revision':'81d1926f67cb8eee2c2be17ca9f793c7c3bd20cc'},
}
MAX_LENGTH = 512
BATCH_SIZE = 8

class Reranker:
    def __init__(self, name='bge_base', local_files_only=True):
        import torch
        from transformers import AutoModelForSequenceClassification,AutoTokenizer
        spec=MODEL_SPECS[name]
        self.name=name
        self.tokenizer=AutoTokenizer.from_pretrained(spec['model_id'],revision=spec['revision'],local_files_only=local_files_only)
        self.model=AutoModelForSequenceClassification.from_pretrained(
            spec['model_id'],revision=spec['revision'],local_files_only=local_files_only,
            torch_dtype=torch.float32,attn_implementation='sdpa').eval()
        self.provenance={**spec,'device':'cpu','dtype':'float32','max_length':MAX_LENGTH,
                         'batch_size':BATCH_SIZE,'document_format':'Title: {title}\nAbstract: {abstract}',
                         'score':'raw cross-encoder logit, not a probability','query':'original query'}

    def score(self, query, papers):
        import torch
        scores=[]
        with torch.inference_mode():
            for start in range(0,len(papers),BATCH_SIZE):
                batch=papers[start:start+BATCH_SIZE]
                pairs=[(query,f'Title: {p["title"]}\nAbstract: {p["abstract"]}') for p in batch]
                encoded=self.tokenizer(pairs,padding=True,truncation=True,max_length=MAX_LENGTH,return_tensors='pt')
                logits=self.model(**encoded).logits.reshape(-1).float()
                if logits.numel()!=len(batch) or not bool(torch.isfinite(logits).all()):
                    raise RuntimeError('Invalid cross-encoder scores')
                scores.extend(logits.tolist())
        return scores

    def rerank(self, query, candidates, metadata):
        if not candidates:return []
        scores=self.score(query,[metadata[c['doc_id']] for c in candidates])
        ranked=[{**c,'rrf_score':c['score'],'score':score,'input_rank':rank}
                for rank,(c,score) in enumerate(zip(candidates,scores),1)]
        return sorted(ranked,key=lambda x:(-x['score'],x['input_rank']))
