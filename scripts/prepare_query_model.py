"""Download and verify the CPU SPECTER2 adhoc-query encoder (public weights)."""
import torch
from transformers import AutoTokenizer
from adapters import AutoAdapterModel
print('Loading SPECTER2 base and tokenizer...',flush=True)
torch.set_num_threads(4)
tokenizer=AutoTokenizer.from_pretrained('allenai/specter2_base')
model=AutoAdapterModel.from_pretrained('allenai/specter2_base')
model.load_adapter('allenai/specter2_adhoc_query',source='hf',set_active=True)
model.eval()
with torch.inference_mode():
 x=tokenizer(['attention mechanism in transformers'],return_tensors='pt',truncation=True,max_length=512,return_token_type_ids=False)
 v=torch.nn.functional.normalize(model(**x).last_hidden_state[:,0,:],p=2,dim=1)
assert v.shape==(1,768) and torch.isfinite(v).all()
print('CPU query encoder verified:',v.shape,flush=True)
