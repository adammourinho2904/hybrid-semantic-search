"""Build a self-contained notebook; support code is embedded, not imported remotely."""
import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]
cells = []

def add(kind, source):
    cell = dict(cell_type=kind, id=f'cell-{len(cells):02d}', metadata={},
                source=dedent(source).strip()+'\n')
    if kind == 'code':
        cell.update(execution_count=None, outputs=[])
    cells.append(cell)

md = lambda source: add('markdown', source)
code = lambda source: add('code', source)

md('''
# Qwen3 embeddings for the searchthearxiv ML subset

Generate **Qwen/Qwen3-Embedding-0.6B** vectors for the full requested subset:
`cs.CV`, `cs.LG`, `cs.CL`, `cs.AI`, `cs.NE`, `cs.RO`, **first submitted in 2012 or later**.
Cross-listed papers qualify. One canonical record per arXiv ID, keeping the **final source occurrence**.
This follows the GitHub project's category/year/ID rules; snapshot contents may differ.
The local snapshot used by your search interface contains **646,042** qualifying papers. This notebook
computes its own count and last chunk; it never assumes that a nonexistent final chunk must exist.

**Colab:** upload this notebook, choose **Runtime → Change runtime type → GPU**, and put the raw
`arxiv-metadata-oai-snapshot.json` in Google Drive. Run the cells in order. The output defaults to Drive.
**Kaggle:** import this notebook, enable an available GPU and Internet, and attach the arXiv metadata
dataset. The notebook detects its JSON file when exactly one match exists. See persistence instructions below.
No OpenAI API key or Hugging Face secret is needed. No Kaggle API secret is needed when the data is attached
through Kaggle's **Add Input** interface.

This notebook does not contact or change your running search engine, BM25, SPECTER vectors, or Qdrant.
It produces a separate collection of artifacts for later ingestion. All generation cells run on the **full subset**
by default; the 1,000-paper benchmark is only a timing sample, not a limit on generation.
''')

md('''
## 1. Install dependencies

Keep the platform's preinstalled CUDA-enabled PyTorch. Do not install FlashAttention: this notebook uses
PyTorch **SDPA**, so it does not require FlashAttention-2 support on T4/P100 GPUs.
The tested Transformers API is pinned; no Sentence Transformers dependency is required.
If the runtime asks for a restart after installation, restart once and rerun from this cell.
''')
code('''
%pip -q install "transformers==4.57.6" "huggingface_hub==0.36.2" "safetensors>=0.4.3" numpy tqdm
''')

md('''
## 2. Paths and settings — edit this cell

Defaults: normalized **1,024-dimensional** vectors; float16 GPU inference and float16 saved arrays;
1,024 input tokens; initial batch size 8 with automatic reduction on GPU out-of-memory.
Changing batch size is safe on resume. Changing the snapshot, model revision, token limit, document format,
precision, dimension, or chunk size requires a **different output folder**.

Documents contain their title and abstract, **without a retrieval instruction**. Authors, dates, categories,
and source positions are saved as metadata. The category/year selection matches the GitHub project;
the document format is deliberately recorded explicitly rather than implying these are Ada-compatible vectors.
''')
code('''
from pathlib import Path
import os

ON_KAGGLE = Path('/kaggle/working').is_dir()
ON_COLAB = not ON_KAGGLE and Path('/content').is_dir()

if ON_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    ARXIV_JSON_PATH = Path('/content/drive/MyDrive/arxiv-metadata-oai-snapshot.json')
    OUTPUT_DIR = Path('/content/drive/MyDrive/qwen3_embeddings_ml_2012_plus')
    WORK_DIR = Path('/content/qwen3_work')
elif ON_KAGGLE:
    matches = sorted(Path('/kaggle/input').rglob('arxiv-metadata-oai-snapshot.json'))
    ARXIV_JSON_PATH = matches[0] if len(matches) == 1 else Path('/kaggle/input/EDIT-ME/arxiv-metadata-oai-snapshot.json')
    OUTPUT_DIR = Path('/kaggle/working/qwen3_embeddings_ml_2012_plus')
    WORK_DIR = Path('/tmp/qwen3_work')  # Temporary source/database stay out of saved notebook outputs.
else:
    ARXIV_JSON_PATH = Path('arxiv-metadata-oai-snapshot.json')
    OUTPUT_DIR = Path('qwen3_embeddings_ml_2012_plus')
    WORK_DIR = Path('qwen3_work')

MODEL_ID = 'Qwen/Qwen3-Embedding-0.6B'
MODEL_REVISION = None       # None: pin current commit on FIRST run; reuse that commit on resume.
MAX_LENGTH = 1024
EMBEDDING_DIM = 1024
BATCH_SIZE = 8              # Starting point; reduced automatically on CUDA OOM.
CHUNK_SIZE = 10_000         # About 20.5 MB of vector data per full float16 chunk.
BENCHMARK_PAPERS = 1000
START_CHUNK = 1             # 1-based, inclusive. Normally leave at 1 to verify/skip completed chunks.
END_CHUNK = None            # Inclusive; None means the actual last chunk.
RESUME_FROM_DIR = None      # Kaggle: folder in an attached PREVIOUS notebook output, otherwise None.

QUERY_INSTRUCTION = 'Given a research question, retrieve scientific papers that address the question.'
assert CHUNK_SIZE > 0 and BATCH_SIZE > 0 and MAX_LENGTH > 0
assert EMBEDDING_DIM == 1024, 'This notebook saves native 1024-dimensional Qwen vectors.'
print('Source:', ARXIV_JSON_PATH)
print('Persistent output:', OUTPUT_DIR)
print('Local staging:', WORK_DIR)
print('Only one GPU is used, even if the platform offers two.')
''')

md('''
## 3. Integrity and subset helpers

Self-contained support code below. It stages the raw JSON on fast runtime disk, computes a SHA-256
fingerprint, and creates a local SQLite subset. This preprocessing is CPU work, not embedding generation.
It reads the source once and keeps only the qualifying canonical papers; it does not load all arXiv into RAM.
Resume verifies source/model/configuration, file checksums, exact paper-ID order, vector shape, finiteness,
and normalization. Keep the fingerprint and verification logic when moving between runtimes.
''')
code((ROOT/'scripts/qwen_subset_support.py').read_text())

md('''
## 4. Prepare the complete subset and freeze the run

The raw source and temporary SQLite subset need several GB of **runtime disk** in addition to the output.
Completed arrays and metadata are written to `OUTPUT_DIR`; temporary runtime data is not your checkpoint.
If a new snapshot or changed settings trigger a mismatch, choose a new output directory instead of deleting
the old manifest. The pinned model revision will also be saved for use by your future query encoder.
''')
code('''
from huggingface_hub import model_info
import json, math, time

t0 = time.perf_counter()
local_source, source_sha256 = stage_source(ARXIV_JSON_PATH, WORK_DIR)
print('Exact source SHA-256:', source_sha256)
subset_db, subset_info = prepare_subset(local_source, source_sha256, WORK_DIR)
paper_count = subset_info['canonical_papers']
total_chunks = math.ceil(paper_count / CHUNK_SIZE)
last_chunk = total_chunks if END_CHUNK is None else END_CHUNK
if not (1 <= START_CHUNK <= last_chunk <= total_chunks):
    raise ValueError(f'Valid chunk range: 1..{total_chunks}; END_CHUNK is inclusive.')

prior = None
for folder in [OUTPUT_DIR, RESUME_FROM_DIR]:
    if folder and (Path(folder)/'run_manifest.json').exists():
        candidate = json.loads((Path(folder)/'run_manifest.json').read_text())
        if prior is not None and candidate['run_fingerprint'] != prior['run_fingerprint']:
            raise ValueError('Output and resume folders belong to different runs.')
        prior = candidate
if MODEL_REVISION is None and prior is not None:
    revision = prior['settings']['model_revision']
else:
    revision = model_info(MODEL_ID, revision=MODEL_REVISION or 'main', token=False).sha

settings = {
    'schema_version': 1, 'preparation_version': PREPARATION_VERSION,
    'source_sha256': source_sha256, **subset_info,
    'model_id': MODEL_ID, 'model_revision': revision,
    'categories': list(CATEGORIES), 'first_submission_year_min': START_YEAR,
    'deduplication': 'final source occurrence; ordered by canonical source_position',
    'document_format': 'Title: {normalized_title}\\nAbstract: {normalized_abstract}',
    'max_length': MAX_LENGTH, 'embedding_dim': EMBEDDING_DIM,
    'pooling': 'last non-padding token', 'normalization': 'L2 in float32',
    'inference_dtype': 'float16', 'save_dtype': 'float16',
    'attention': 'sdpa', 'chunk_size': CHUNK_SIZE,
    'query_instruction': QUERY_INSTRUCTION,
    'query_format': 'Instruct: {instruction}\\nQuery:{original_query}',
}
if prior is not None and prior['settings'] != settings:
    raise ValueError('Snapshot/model/settings changed. Use another OUTPUT_DIR or restore the old settings.')
initialize_output(OUTPUT_DIR, settings)
print(f'{paper_count:,} canonical papers; {total_chunks} chunks; assigned {START_CHUNK}..{last_chunk}.')
print('Pinned model revision:', revision)
print(f'Preparation completed in {time.perf_counter()-t0:.1f}s.')
print(f'Raw float16 vector data: {paper_count*EMBEDDING_DIM*2/1e9:.2f} GB, plus metadata/checksums.')
''')

md('''
## 5. Load Qwen on the GPU and define the encoder

The model is loaded once, in evaluation mode. Qwen uses **last-token pooling**, not SPECTER's CLS pooling.
L2 normalization is computed in float32 before saving float16 vectors. CPU-only generation intentionally
stops here; select a GPU runtime. No claim about generation speed is made until the benchmark runs.
''')
code('''
import gc, platform
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoTokenizer, AutoModel
from tqdm.auto import tqdm

if not torch.cuda.is_available():
    raise RuntimeError('Select a GPU runtime in Colab/Kaggle, then rerun this notebook.')
device = torch.device('cuda:0')
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=revision, padding_side='left', token=False)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token
model = AutoModel.from_pretrained(
    MODEL_ID, revision=revision, torch_dtype=torch.float16,
    attn_implementation='sdpa', token=False,
).to(device).eval()
model.config.use_cache = False
assert model.config.hidden_size == EMBEDDING_DIM
effective_batch_size = BATCH_SIZE

runtime_info = {
    'python': platform.python_version(), 'torch': torch.__version__,
    'transformers': transformers.__version__, 'numpy': np.__version__,
    'gpu': torch.cuda.get_device_name(0),
}
print(runtime_info)
print('GPU memory GB:', round(torch.cuda.get_device_properties(0).total_memory/1e9,2))

def last_token_pool(hidden, attention_mask):
    if bool(torch.all(attention_mask[:, -1] == 1)):
        return hidden[:, -1]
    positions = attention_mask.sum(dim=1) - 1
    return hidden[torch.arange(hidden.shape[0], device=hidden.device), positions]

def encode_one_batch(texts):
    with torch.inference_mode():
        batch = tokenizer(texts, max_length=MAX_LENGTH, truncation=True,
                          padding=True, return_tensors='pt').to(device)
        output = model(**batch, use_cache=False)
        pooled = last_token_pool(output.last_hidden_state, batch['attention_mask']).float()
        return F.normalize(pooled,p=2,dim=1).cpu().numpy()

def encode_documents(texts, description='Encoding'):
    global effective_batch_size
    result = np.empty((len(texts), EMBEDDING_DIM), dtype=np.float32)
    offset = 0
    with tqdm(total=len(texts), desc=description, unit='paper') as bar:
        while offset < len(texts):
            take = min(effective_batch_size, len(texts)-offset)
            try:
                values = encode_one_batch(texts[offset:offset+take])
            except torch.cuda.OutOfMemoryError:
                if take == 1:
                    raise RuntimeError('CUDA OOM at batch size 1. Restart and use a lower MAX_LENGTH with a NEW output folder.') from None
                effective_batch_size = max(1, take//2)
                gc.collect()
                torch.cuda.empty_cache()
                print('Reducing batch size to',effective_batch_size,flush=True)
                continue
            result[offset:offset+take] = values
            offset += take
            bar.update(take)
    return result
''')

md('''
## 6. Benchmark the first 1,000 papers — then run the generation cell

This measures GPU encoding, including tokenization and transfer, after a small warm-up. Model download,
subset preparation, chunk saves, and verification are excluded. Early-paper lengths may not represent the
whole dataset; the printed ETA is an estimate, not a guaranteed completion time. The benchmark papers
are encoded again in the main run so the final chunk files have one uniform format.
''')
code('''
sample_rows = load_chunk(subset_db, 1, min(BENCHMARK_PAPERS, paper_count))
sample_texts = [document_text(row) for row in sample_rows]
_ = encode_one_batch(sample_texts[:min(2,len(sample_texts))])
torch.cuda.synchronize()
t0 = time.perf_counter()
sample_vectors = encode_documents(sample_texts, 'Benchmark')
torch.cuda.synchronize()
seconds = time.perf_counter()-t0
rate = len(sample_rows)/seconds
lengths = tokenizer(sample_texts, add_special_tokens=True, truncation=False)['input_ids']
truncated = sum(len(ids)>MAX_LENGTH for ids in lengths)
benchmark = dict(papers=len(sample_rows),seconds=seconds,papers_per_second=rate,
                 sample_over_token_limit=truncated,max_length=MAX_LENGTH,
                 estimated_full_encoding_hours=paper_count/rate/3600,
                 effective_batch_size=effective_batch_size,runtime=runtime_info)
json_write(OUTPUT_DIR/'benchmark.json',benchmark)
print(json.dumps(benchmark,indent=2))
del sample_vectors, sample_rows, sample_texts, lengths
gc.collect()
''')

md('''
## 7. Generate the assigned range — full subset by default

Each chunk saves: **vectors + IDs in exact row order + full metadata + completion/checksum manifest**.
Verified completed chunks are skipped on rerun. An interrupted chunk without its completion marker is
regenerated; verified chunks are never silently replaced. A checksum mismatch stops for investigation.
If you intentionally changed the encoder code, start a new output directory/version.

Keep this cell running within the provider's normal limits. When a session ends, start a GPU session and
rerun the notebook with the same source and settings. On Colab, completed Drive chunks survive. On Kaggle,
follow the output persistence instructions below. Do not run two workers writing the same output directory.
''')
code('''
from datetime import datetime, timezone

session_started = time.perf_counter()
encoded_this_session = 0
for index in range(START_CHUNK,last_chunk+1):
    rows = load_chunk(subset_db,index,CHUNK_SIZE)
    expected_ids = [row['doc_id'] for row in rows]
    if not rows:
        raise RuntimeError(f'Unexpected empty prepared chunk {index}; source/configuration changed.')
    existing = verify_chunk(OUTPUT_DIR,index,settings,expected_ids)
    if existing is None:
        existing = import_completed_chunk(RESUME_FROM_DIR,OUTPUT_DIR,index,settings,expected_ids)
    if existing is not None:
        print(f'Chunk {index}/{total_chunks}: verified and skipped {len(rows):,} papers.',flush=True)
        continue
    print(f'Chunk {index}/{total_chunks}: {len(rows):,} papers; first={expected_ids[0]}, last={expected_ids[-1]}',flush=True)
    chunk_started = time.perf_counter()
    embeddings = encode_documents([document_text(row) for row in rows],f'Chunk {index}')
    record = save_chunk(OUTPUT_DIR,index,settings,rows,embeddings,{
        **runtime_info,'effective_batch_size':effective_batch_size,
        'created_at':datetime.now(timezone.utc).isoformat(),
        'encoding_seconds':time.perf_counter()-chunk_started,
    })
    encoded_this_session += len(rows)
    print(f'Saved and verified in {time.perf_counter()-chunk_started:.1f}s; '
          f'norms {record["norm_min"]:.6f}..{record["norm_max"]:.6f}',flush=True)
    del embeddings,rows
    gc.collect()
    json_write(OUTPUT_DIR/'last_progress.json',{
        'run_fingerprint':settings_hash(settings),'last_completed_chunk':index,
        'total_chunks':total_chunks,'encoded_this_session':encoded_this_session,
        'session_seconds':time.perf_counter()-session_started,
        'note':'Informational only. Per-chunk manifests determine what is complete.',
    })
print('Assigned range completed. Run the final verification cell.')
''')

md('''
## 8. Verify completeness

This re-reads all completed chunk files, including checksums and ID order. It can take time on Drive.
It verifies existing files without encoding missing papers. An assigned partial range is not falsely
reported as a complete dataset. Keep the entire output directory, especially `run_manifest.json`.
''')
code('''
completed = []
missing = []
for index in tqdm(range(1,total_chunks+1),desc='Verifying all chunks'):
    if not chunk_paths(OUTPUT_DIR,index)['manifest'].exists():
        missing.append(index)
        continue
    rows = load_chunk(subset_db,index,CHUNK_SIZE)
    record = verify_chunk(OUTPUT_DIR,index,settings,[row['doc_id'] for row in rows])
    completed.append({'chunk_index':index,'rows':record['rows'],'first_id':record['first_id'],'last_id':record['last_id']})
verified_papers = sum(record['rows'] for record in completed)
complete = not missing and verified_papers==paper_count
summary = dict(complete=complete,run_fingerprint=settings_hash(settings),
               expected_papers=paper_count,verified_papers=verified_papers,
               expected_chunks=total_chunks,completed_chunks=completed,missing_chunks=missing)
json_write(OUTPUT_DIR/'completion.json',summary)
print(f'Verified {verified_papers:,}/{paper_count:,} papers in {len(completed)}/{total_chunks} chunks.')
print('COMPLETE' if complete else f'Incomplete; missing chunks: {missing}')
print('Output directory:',OUTPUT_DIR)
''')

md('''
## Resume on Kaggle or another provider

- `/kaggle/working` is session output, **not equivalent to mounted persistent Drive**. Save a notebook
  version with output before discarding the session. Use Kaggle's **Save Version / Save & Run All** flow
  as appropriate, and verify that the generated files appear in the saved version's Output tab.
- To resume, attach that saved notebook output as an input in a new session. Set `RESUME_FROM_DIR`
  to its `qwen3_embeddings_ml_2012_plus` folder under `/kaggle/input/...`. Keep `OUTPUT_DIR` under
  writable `/kaggle/working`. Matching completed chunks will be verified and copied into the new output.
- Set `END_CHUNK` to a manageable inclusive chunk number if necessary to finish and save a version within
  your available session time. After saving, increase it on a later run; completed chunks are skipped.
- Kaggle can offer T4 or P100 GPUs, subject to account quota/availability. This notebook uses one GPU.
  Enabling Internet is needed for package/model downloads. Attach source data rather than downloading
  a fresh arXiv version on every session, because a changed source snapshot correctly blocks resume.
- Other GPU hosts can run the same notebook after setting the three paths. Place `OUTPUT_DIR` on
  storage that actually persists beyond that host's session; keep the same model revision and settings.

## Later ingestion and local query encoding

Do **not** insert these vectors into the existing SPECTER collection. Qwen's native dimension is 1,024,
and its embedding space differs even from models with the same dimension. A new Qdrant collection is required.
For row `j`, `chunk_XXXXX.ids.json[j]` identifies `chunk_XXXXX.embeddings.npy[j]` and its metadata entry.
The vectors are already normalized. Float16 storage does not require regenerating them in float32.

Use this **same pinned model revision**, tokenizer, token limit, last-token pooling, and normalization for
future queries. Prefix the original query with the recorded instruction:

```text
Instruct: Given a research question, retrieve scientific papers that address the question.
Query:<original query>
```

This instruction specifies the retrieval task; it does not rewrite the question into scientific terminology.
CPU queries can use float32 inference for compatibility while preserving the pooling/normalization contract.
Avoid changing the document representation or instruction after looking at test results without declaring
a new experiment. Generation alone does not establish that Qwen improves relevance.

## Sources and free compute (checked 22 October 2026)

- [Qwen3-Embedding-0.6B official model card](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B):
  model, last-token pooling, normalization, query instructions, Apache-2.0 license.
- [searchthearxiv corpus code](https://github.com/augustwester/searchthearxiv/blob/main/data/embed.py)
  and [paper/filter code](https://github.com/augustwester/searchthearxiv/blob/main/data/paper.py).
- [Kaggle GPU usage](https://www.kaggle.com/docs/efficient-gpu-usage): free weekly GPU quota;
  documentation describes 30 hours or sometimes more, subject to demand/resources. Check your account meter.
- [Colab FAQ](https://research.google.com/colaboratory/faq.html): free GPUs and session limits are dynamic,
  availability is not guaranteed.
- [Lightning AI billing](https://studio.lightning.ai/docs/platform/overview/faq/billing/): eligible users may
  receive promotional credits. GPU workloads consume credits; do not assume a guaranteed recurring free GPU allowance.
- [AWS Studio Lab](https://docs.aws.amazon.com/sagemaker/latest/dg/studio-lab.html): no longer accepts new
  customers. Existing users can still use its free compute; it is not a new-account alternative.

**Local validation:** notebook structure and CPU subset/resume/checksum logic can be tested without a GPU.
The actual GPU generation speed and maximum safe batch size must be established in your runtime.
''')

notebook = dict(cells=cells, metadata={
    'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
    'language_info':{'name':'python','version':'3.12'},
    'colab':{'name':'qwen3_embedding_generation_ml_subset.ipynb','provenance':[]},
    'accelerator':'GPU',
}, nbformat=4, nbformat_minor=5)
target=ROOT/'qwen3_embedding_generation_ml_subset.ipynb'
target.write_text(json.dumps(notebook,indent=1,ensure_ascii=False)+'\n')
print(target)

if __name__ == '__main__':
    for index, cell in enumerate(cells):
        if cell['cell_type']=='code' and not cell['source'].startswith('%pip'):
            compile(cell['source'],f'notebook-cell-{index}','exec')
    print(f'Validated Python syntax in {sum(c["cell_type"]=="code" for c in cells)} code cells (pip magic excluded).')
