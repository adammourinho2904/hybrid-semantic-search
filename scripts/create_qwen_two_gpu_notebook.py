"""Create a separate dual-GPU notebook without altering the single-GPU version."""
import json
from pathlib import Path
from textwrap import dedent

ROOT=Path(__file__).resolve().parents[1]
ENCODER=dedent('''
import gc, os, platform, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoTokenizer, AutoModel
from tqdm.auto import tqdm

if torch.cuda.device_count() < 2:
    raise RuntimeError('This notebook needs TWO visible GPUs. In Kaggle choose GPU T4 x2. For one GPU, use the original single-GPU notebook.')

# Two persistent model replicas: no per-batch model copying between GPUs.
models, tokenizers = [], []
for gpu in range(2):
    tok = AutoTokenizer.from_pretrained(MODEL_ID,revision=revision,padding_side='left',token=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    replica = AutoModel.from_pretrained(
        MODEL_ID,revision=revision,torch_dtype=torch.float16,
        attn_implementation='sdpa',token=False,
    ).to(f'cuda:{gpu}').eval()
    replica.config.use_cache = False
    assert replica.config.hidden_size == EMBEDDING_DIM
    models.append(replica)
    tokenizers.append(tok)

tokenizer = tokenizers[0]  # Used only by the benchmark's token-length diagnostic.
gpu_batch_sizes = [BATCH_SIZE,BATCH_SIZE]  # Batch size is PER GPU, not shared.
effective_batch_size = min(gpu_batch_sizes)
runtime_info = {
    'python':platform.python_version(),'torch':torch.__version__,
    'transformers':transformers.__version__,'numpy':np.__version__,
    'parallelism':'two persistent replicas; alternating input rows; original output order',
    'gpus':[{'index':g,'name':torch.cuda.get_device_name(g),
             'memory_gb':round(torch.cuda.get_device_properties(g).total_memory/1e9,2)} for g in range(2)],
    'batch_sizes_per_gpu':gpu_batch_sizes.copy(),
}
print(runtime_info)

def last_token_pool(hidden,attention_mask):
    if bool(torch.all(attention_mask[:,-1] == 1)):
        return hidden[:,-1]
    positions = attention_mask.sum(dim=1)-1
    return hidden[torch.arange(hidden.shape[0],device=hidden.device),positions]

def encode_gpu_batch(gpu,texts):
    # Inference mode is thread-local, so enter it INSIDE each worker call.
    with torch.cuda.device(gpu),torch.inference_mode():
        batch = tokenizers[gpu](texts,max_length=MAX_LENGTH,truncation=True,
                                padding=True,return_tensors='pt').to(f'cuda:{gpu}')
        output = models[gpu](**batch,use_cache=False)
        pooled = last_token_pool(output.last_hidden_state,batch['attention_mask']).float()
        return F.normalize(pooled,p=2,dim=1).cpu().numpy()

def sync_gpus():
    for gpu in range(2):
        torch.cuda.synchronize(gpu)

def encode_shard(gpu,texts,description,stop_event):
    vectors = np.empty((len(texts),EMBEDDING_DIM),dtype=np.float32)
    offset = 0
    with tqdm(total=len(texts),desc=f'{description} GPU {gpu}',unit='paper',position=gpu,leave=False) as bar:
        while offset < len(texts):
            if stop_event.is_set():
                raise RuntimeError('Other worker stopped; incomplete chunk will not be saved.')
            take = min(gpu_batch_sizes[gpu],len(texts)-offset)
            try:
                values = encode_gpu_batch(gpu,texts[offset:offset+take])
            except torch.cuda.OutOfMemoryError:
                if take == 1:
                    raise RuntimeError(f'GPU {gpu}: OOM at batch size 1. Reduce MAX_LENGTH and use a new output folder.') from None
                gpu_batch_sizes[gpu] = max(1,take//2)
                gc.collect()
                with torch.cuda.device(gpu):
                    torch.cuda.empty_cache()
                print(f'GPU {gpu}: reducing batch size to {gpu_batch_sizes[gpu]}',flush=True)
                continue
            vectors[offset:offset+take] = values
            offset += take
            bar.update(take)
    return vectors

def encode_documents(texts,description='Encoding'):
    global effective_batch_size
    result = np.empty((len(texts),EMBEDDING_DIM),dtype=np.float32)
    stop_event = threading.Event()
    # GPU 0 takes rows 0,2,4,...; GPU 1 takes rows 1,3,5,... .
    # Scatter results back to those EXACT positions, regardless of finish order.
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {pool.submit(encode_shard,gpu,texts[gpu::2],description,stop_event):gpu
                for gpu in range(2) if texts[gpu::2]}
        try:
            for future in as_completed(jobs):
                gpu = jobs[future]
                result[gpu::2] = future.result()
        except BaseException:
            stop_event.set()
            for future in jobs:
                future.cancel()
            raise
    effective_batch_size = min(gpu_batch_sizes)
    runtime_info['batch_sizes_per_gpu'] = gpu_batch_sizes.copy()
    return result
''').strip()+'\n'

BENCHMARK=dedent('''
sample_rows = load_chunk(subset_db,1,min(BENCHMARK_PAPERS,paper_count))
sample_texts = [document_text(row) for row in sample_rows]
for gpu in range(2):
    _ = encode_gpu_batch(gpu,sample_texts[:min(2,len(sample_texts))])
    torch.cuda.reset_peak_memory_stats(gpu)
sync_gpus()
t0 = time.perf_counter()
sample_vectors = encode_documents(sample_texts,'Two-GPU benchmark')
sync_gpus()
seconds = time.perf_counter()-t0
rate = len(sample_rows)/seconds

# A live check on YOUR GPUs: verify alternating-row assembly against GPU 0.
check_count = min(6,len(sample_texts))
references = np.concatenate([encode_gpu_batch(0,[text]) for text in sample_texts[:check_count]])
cosines = np.sum(references*sample_vectors[:check_count],axis=1)
if not np.all(cosines > .999):
    raise RuntimeError(f'Two-GPU alignment/numerical check failed: {cosines}. Do not generate chunks.')

lengths = tokenizer(sample_texts,add_special_tokens=True,truncation=False)['input_ids']
truncated = sum(len(ids)>MAX_LENGTH for ids in lengths)
benchmark = dict(papers=len(sample_rows),seconds=seconds,papers_per_second=rate,
                 sample_over_token_limit=truncated,max_length=MAX_LENGTH,
                 estimated_full_encoding_hours=paper_count/rate/3600,
                 batch_sizes_per_gpu=gpu_batch_sizes.copy(),
                 parallel_order_check_min_cosine=float(cosines.min()),
                 peak_gpu_memory_gb=[round(torch.cuda.max_memory_allocated(g)/1e9,2) for g in range(2)],
                 runtime=runtime_info)
json_write(OUTPUT_DIR/'benchmark_two_gpu.json',benchmark)
print(json.dumps(benchmark,indent=2))
del sample_vectors,sample_rows,sample_texts,lengths,references
gc.collect()
''').strip()+'\n'

def build():
    notebook=json.loads((ROOT/'qwen3_embedding_generation_ml_subset.ipynb').read_text())
    replaced_encoder=replaced_benchmark=False
    for cell in notebook['cells']:
        text=cell['source']
        if cell['cell_type']=='code':
            if 'def encode_one_batch(texts):' in text:
                text=ENCODER;replaced_encoder=True
            elif 'sample_rows = load_chunk' in text:
                text=BENCHMARK;replaced_benchmark=True
            elif 'Only one GPU is used' in text:
                text=text.replace("print('Only one GPU is used, even if the platform offers two.')", "print('Requires two visible GPUs. Select GPU T4 x2 in Kaggle.')")
            elif 'record = save_chunk' in text:
                text=text.replace("'effective_batch_size':effective_batch_size", "'batch_sizes_per_gpu':gpu_batch_sizes.copy()")
        else:
            text=text.replace('# Qwen3 embeddings for the searchthearxiv ML subset',
                '# Qwen3 embeddings for the searchthearxiv ML subset — TWO GPUs')
            text=text.replace('**Colab:** upload this notebook, choose **Runtime → Change runtime type → GPU**, and put the raw\n`arxiv-metadata-oai-snapshot.json` in Google Drive. Run the cells in order. The output defaults to Drive.',
                '**This version requires two visible CUDA GPUs.** On Kaggle choose **GPU T4 ×2**.\nFor a single GPU or a typical Colab runtime, use the original single-GPU notebook.\nThe same source/model/settings and chunk format allow resuming existing single-GPU chunks.')
            text=text.replace('initial batch size 8 with automatic reduction on GPU out-of-memory.',
                'initial batch size **8 per GPU** (up to 16 papers concurrently), with independent OOM reductions.')
            text=text.replace('## 5. Load Qwen on the GPU and define the encoder',
                '## 5. Load one Qwen replica on EACH GPU and define the parallel encoder')
            text=text.replace('The model is loaded once, in evaluation mode.',
                'One persistent replica is loaded on each GPU, in evaluation mode. Two worker threads tokenize and encode alternating rows concurrently. Results return to their exact original positions before saving; files are written only by the main thread.')
            text=text.replace('It can take time on Drive.', 'It can take time on persistent/cloud storage.')
            text=text.replace('This notebook uses one GPU.', 'This version uses both visible GPUs.')
            text=text.replace('It measures GPU encoding', 'It measures two-GPU encoding')
            if '## 6. Benchmark' in text:
                text += ('\nBoth GPUs are warmed up and synchronized. The benchmark additionally compares six parallel outputs '
                         'against GPU 0 to catch row-order or numerical mismatches before generation. It reports total '
                         'throughput, batch size per GPU, and peak GPU memory. Do not assume a 2× speedup.\n')
        cell['source']=text
    assert replaced_encoder and replaced_benchmark
    for i,cell in enumerate(notebook['cells']):
        if cell['cell_type']=='code' and not cell['source'].startswith('%pip'):
            compile(cell['source'],f'two-gpu-cell-{i}','exec')
    name='qwen3_embedding_generation_ml_subset_2gpu.ipynb'
    notebook['metadata']['colab']['name']=name
    target=ROOT/name
    target.write_text(json.dumps(notebook,indent=1,ensure_ascii=False)+'\n')
    print(target)
    return target

if __name__=='__main__':build()
