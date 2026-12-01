import ast
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor,as_completed
import gc
import json
from pathlib import Path
import threading
import types
import unittest
from unittest.mock import patch
import numpy as np
import torch
from tqdm.auto import tqdm
from scripts.create_qwen_two_gpu_notebook import ENCODER

ROOT=Path(__file__).resolve().parents[1]

class Batch(dict):
    def to(self,device):return self

class Tokenizer:
    def __call__(self,texts,**kwargs):
        return Batch(input_ids=torch.tensor([[int(t),int(t)+1] for t in texts]),
                     attention_mask=torch.ones((len(texts),2),dtype=torch.int64))

class Model:
    def __init__(self,gpu,barrier=None,fail=False):
        self.gpu=gpu;self.barrier=barrier;self.entered=False;self.fail=fail;self.calls=0
    def __call__(self,input_ids,attention_mask,**kwargs):
        self.calls+=1
        assert torch.is_inference_mode_enabled(), 'Inference mode missing inside worker thread.'
        if self.fail:raise ValueError('Simulated model failure')
        if self.gpu==1 and len(input_ids)>2:raise torch.cuda.OutOfMemoryError('Simulated per-GPU OOM')
        if self.barrier and not self.entered:
            self.entered=True;self.barrier.wait(timeout=5)
        x=input_ids.float()
        hidden=torch.stack([x+1,torch.ones_like(x),x+2,x+3],dim=-1)
        return types.SimpleNamespace(last_hidden_state=hidden)

def encoder_namespace(models):
    scope=dict(np=np,torch=torch,F=torch.nn.functional,threading=threading,gc=gc,
               ThreadPoolExecutor=ThreadPoolExecutor,as_completed=as_completed,
               tqdm=lambda **kw:tqdm(**kw,disable=True),models=models,
               tokenizers=[Tokenizer(),Tokenizer()],gpu_batch_sizes=[8,8],
               effective_batch_size=8,runtime_info={},EMBEDDING_DIM=4,MAX_LENGTH=1024)
    functions=[node for node in ast.parse(ENCODER).body if isinstance(node,ast.FunctionDef)]
    exec(compile(ast.Module(body=functions,type_ignores=[]),'dual-gpu-functions','exec'),scope)
    return scope

class TwoGpuTests(unittest.TestCase):
    def test_parallel_order_and_independent_oom_recovery(self):
        barrier=threading.Barrier(2)
        models=[Model(0,barrier),Model(1,barrier)]
        scope=encoder_namespace(models)
        with patch.object(torch.cuda,'device',lambda gpu:nullcontext()),patch.object(torch.cuda,'empty_cache',lambda:None):
            out=scope['encode_documents']([str(i) for i in range(35)])
        expected=np.array([[i+2,1,i+3,i+4] for i in range(35)],dtype=np.float32)
        expected/=np.linalg.norm(expected,axis=1,keepdims=True)
        np.testing.assert_allclose(out,expected,rtol=1e-6,atol=1e-6)
        self.assertEqual(scope['gpu_batch_sizes'],[8,2])
        self.assertTrue(all(m.entered and m.calls>0 for m in models))

    def test_single_row_empty_input_and_worker_failure(self):
        scope=encoder_namespace([Model(0),Model(1)])
        with patch.object(torch.cuda,'device',lambda gpu:nullcontext()),patch.object(torch.cuda,'empty_cache',lambda:None):
            self.assertEqual(scope['encode_documents']([]).shape,(0,4))
            self.assertEqual(scope['encode_documents'](['7']).shape,(1,4))
            scope['models'][1].fail=True
            with self.assertRaises(ValueError):scope['encode_documents'](['1','2'])

    def test_notebook_syntax_and_resume_contract(self):
        single=json.loads((ROOT/'qwen3_embedding_generation_ml_subset.ipynb').read_text())
        dual=json.loads((ROOT/'qwen3_embedding_generation_ml_subset_2gpu.ipynb').read_text())
        self.assertEqual(len(single['cells']),len(dual['cells']))
        for original,updated in zip(single['cells'],dual['cells']):
            if updated['cell_type']!='code':continue
            self.assertIsNone(updated['execution_count']);self.assertEqual(updated['outputs'],[])
            if not updated['source'].startswith('%pip'):compile(updated['source'],'dual-cell','exec')
            if 'settings = {' in original['source'] or 'def prepare_subset(' in original['source']:
                self.assertEqual(original['source'],updated['source'])
        self.assertTrue(any(c['source']==ENCODER for c in dual['cells']))

if __name__=='__main__':unittest.main()
