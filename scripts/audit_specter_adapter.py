"""Evaluation-only adapter activation check; does not touch the running backend."""
from pathlib import Path
import sys,os,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
import torch,numpy as np
from evaluation.dense_encoders import QueryEncoder
torch.set_num_threads(4)
e=QueryEncoder('specter2');calls=[];hooks=[]
active=str(e.model.active_adapters)
for name,module in e.model.named_modules():
 if '.adapters.' in name and name.endswith('[QRY]'):
  hooks.append(module.register_forward_hook(lambda m,a,o,n=name:calls.append(n)))
query='How can I find scientific papers about learning from examples?'
v=e.encode(query)
for h in hooks:h.remove()
result={'query':query,'active_adapters':active,'active_adapters_after_forward':str(e.model.active_adapters),'adapter_names':list(e.model.adapters_config.adapters),'query_adapter_forward_calls':calls,'provenance':e.provenance}
e.model.set_active_adapters(None);baseline=e.encode(query)
result['cosine_active_vs_disabled']=float(np.dot(v,baseline));result['max_abs_active_vs_disabled']=float(np.max(np.abs(v-baseline)))
assert '[QRY]' in active and calls and result['max_abs_active_vs_disabled']>0
(ROOT/'reports/full_benchmark_v1/specter_adapter_audit.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
