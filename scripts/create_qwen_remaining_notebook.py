"""Build a standalone two-GPU notebook pinned to the existing verified Qwen run."""
import json
from pathlib import Path
from textwrap import dedent

ROOT=Path(__file__).resolve().parents[1]
NAME='qwen3_embedding_generation_remaining_2gpu.ipynb'

def build():
    old=json.loads((ROOT/'datasets/qwen3_embeddings_ml_2012_plus/run_manifest.json').read_text())
    reference={**old,'full_canonical_papers':3215242}
    nb=json.loads((ROOT/'qwen3_embedding_generation_ml_subset_2gpu.ipynb').read_text())
    cells=nb['cells']
    cells[0]['source']=dedent('''
    # Qwen3: all remaining arXiv papers — Kaggle T4 ×2

    Encode **2,569,200 remaining papers**, excluding the **646,042 papers already embedded**.
    Covers all remaining categories and years, including legacy arXiv IDs. Expected: **257 chunks**
    (256 × 10,000 and one × 9,200). Chunk numbers start at **1 in a separate output directory**;
    they do not continue the old subset's chunk numbering.

    **Kaggle setup:** import this notebook, select **GPU T4 ×2**, enable Internet for package/model
    downloads, and attach the **same arXiv metadata dataset version used in the earlier run**.
    Run the cells in order. No API secrets are needed. You do **not** need to upload the old embeddings.

    The notebook reconstructs the old subset's exact canonical IDs from that snapshot and checks
    their count and ordered-ID SHA-256 against your verified original run. A different snapshot stops
    before GPU generation. Repeated IDs keep the final source occurrence before exclusion.

    Model revision, title/abstract format, token limit, pooling, normalization and precision are pinned
    to your existing Qwen vectors, so both sets can later share a Qwen collection. This notebook only
    writes new files: it never contacts your search API or changes Qdrant/SPECTER/BM25.
    ''').strip()+'\n'
    cells[3]['source']=dedent('''
    ## 2. Paths and settings

    Keep the encoding settings pinned below to remain compatible with existing embeddings.
    `BATCH_SIZE` is per GPU and may change on resume. Set `END_CHUNK` to a manageable inclusive number
    to split the work across saved Kaggle sessions. `None` attempts all 257 chunks within platform limits.
    `START_CHUNK`/`END_CHUNK` affect assignment only; they do not change the underlying paper order.

    Remaining vectors alone occupy about **5.26 GB**, plus full metadata/manifests. CPU preparation also
    needs several GB of temporary disk. It reads the attached snapshot directly, without making a second
    raw JSON copy. Keep the original snapshot version attached for later sessions.
    ''').strip()+'\n'
    config=cells[4]['source'].replace('qwen3_embeddings_ml_2012_plus','qwen3_embeddings_remaining')
    config=config.replace("Path('/tmp/qwen3_work')", "Path('/kaggle/temp/qwen3_remaining_work')")
    config=config.replace("MODEL_REVISION = None", "MODEL_REVISION = '"+old['settings']['model_revision']+"'")
    config=config.replace('# None: pin current commit on FIRST run; reuse that commit on resume.', '# Pinned to your existing vectors; do not change.')
    config=config.replace('qwen3_work','qwen3_remaining_work')
    config+='\n# Small identity reference only; no old vectors or private credentials are embedded.\nEXCLUSION_REFERENCE = '+repr(reference)+'\n'
    cells[4]['source']=config
    cells[5]['source']='## 3. Self-contained preparation and integrity helpers\n\nRun this definitions cell once. The next cell performs CPU scanning and prints progress; GPUs are used only afterward. Checksums and manifests protect resume and row alignment.\n'
    support=(ROOT/'scripts/qwen_subset_support.py').read_text().strip()+'\n'
    extra=(ROOT/'scripts/qwen_remaining_support.py').read_text().replace('from scripts.qwen_subset_support import canonical_row,settings_hash\n','')
    cells[6]['source']=support+'\n'+extra
    cells[7]['source']='## 4. Verify the old exclusion set and prepare the remainder\n\nThis CPU/disk step scans all source records, keeps their final occurrence, and verifies the exact old subset ID digest. It can take several minutes; progress prints every 100,000 records. It does not generate embeddings.\n'
    cells[8]['source']=dedent('''
    import json, math, time, shutil

    t0 = time.perf_counter()
    source_sha256 = fingerprint_remaining_source(ARXIV_JSON_PATH, EXCLUSION_REFERENCE)
    subset_db, subset_info = prepare_remaining(ARXIV_JSON_PATH,source_sha256,WORK_DIR,EXCLUSION_REFERENCE)
    paper_count = subset_info['canonical_papers']
    total_chunks = math.ceil(paper_count / CHUNK_SIZE)
    last_chunk = total_chunks if END_CHUNK is None else END_CHUNK
    if not (1 <= START_CHUNK <= last_chunk <= total_chunks):
        raise ValueError(f'Valid remaining chunk range: 1..{total_chunks}; END_CHUNK is inclusive.')
    old = EXCLUSION_REFERENCE['settings']
    revision = MODEL_REVISION
    contract = dict(model_id=MODEL_ID,model_revision=revision,max_length=MAX_LENGTH,
                    embedding_dim=EMBEDDING_DIM,chunk_size=CHUNK_SIZE,query_instruction=QUERY_INSTRUCTION)
    if any(old[key] != value for key,value in contract.items()):
        raise ValueError('Encoding contract differs from existing vectors. Restore the pinned settings.')
    settings = {
        'schema_version':1,'preparation_version':REMAINING_PREPARATION_VERSION,
        'source_sha256':source_sha256,**subset_info,**contract,
        'selection':'all canonical papers minus exact verified existing Qwen subset',
        'excluded_run_fingerprint':EXCLUSION_REFERENCE['run_fingerprint'],
        'deduplication':old['deduplication'],'document_format':old['document_format'],
        'pooling':old['pooling'],'normalization':old['normalization'],
        'inference_dtype':old['inference_dtype'],'save_dtype':old['save_dtype'],
        'attention':old['attention'],'query_format':old['query_format'],
    }
    for folder in [OUTPUT_DIR,RESUME_FROM_DIR]:
        if folder and (Path(folder)/'run_manifest.json').exists():
            prior=json.loads((Path(folder)/'run_manifest.json').read_text())
            if prior['settings'] != settings or prior['run_fingerprint'] != settings_hash(settings):
                raise ValueError('Resume/output folder belongs to a different run. Use the remaining-run output, not the old ML subset.')
    initialize_output(OUTPUT_DIR,settings)
    json_write(OUTPUT_DIR/'exclusion_reference.json',EXCLUSION_REFERENCE)
    print(f'{paper_count:,} remaining papers; {total_chunks} chunks; assigned {START_CHUNK}..{last_chunk}.')
    print('Excluded old papers:',subset_info['excluded_papers'])
    print('Pinned model revision:',revision)
    print(f'Preparation completed in {time.perf_counter()-t0:.1f}s.')
    print(f'Vectors: {paper_count*EMBEDDING_DIM*2/1e9:.2f} GB, plus full metadata/checksums.')
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    print(f'Output filesystem free: {shutil.disk_usage(OUTPUT_DIR).free/1e9:.1f} GB')
    ''').strip()+'\n'
    cells[11]['source']=cells[11]['source'].replace('first 1,000 papers','first 1,000 remaining papers').replace('subset preparation','remainder preparation')
    cells[13]['source']=cells[13]['source'].replace('full subset by default','all remaining papers by default')
    cells[17]['source']=dedent('''
    ## Kaggle saving, resume, and parallel sessions

    - Save a notebook version **with outputs**, and verify the chunk files in its Output tab before
      discarding the session. Checkpoint files under `/kaggle/working` must be preserved through Kaggle's
      output-saving flow; they are not automatically permanent across arbitrary new sessions.
    - Attach a saved **remaining-run** notebook output as an input in a new session. Set `RESUME_FROM_DIR`
      to its `qwen3_embeddings_remaining` folder under `/kaggle/input/...`. Keep `OUTPUT_DIR` writable
      under `/kaggle/working`. Matching completed chunks are verified and copied; missing chunks encode.
    - `RESUME_FROM_DIR` is for this new run. Never point it at the old ML subset chunks: these have a
      different selection, manifest and chunk numbering and must remain separate.
    - To divide work across sessions, use disjoint inclusive remaining chunk ranges, e.g. **1–80**,
      **81–160**, **161–257**. Each session still uses both GPUs. Keep every saved range's complete folder
      and manifest, and collect the nonoverlapping chunk files later. A partial range is correctly
      reported as incomplete by the final verification cell. The final chunk has 9,200 rows, not 10,000.
    - Rerunning a completed chunk checks hashes and exact IDs, then skips encoding. If interrupted
      without a completion marker, that incomplete chunk is regenerated. No GPU work is spent on the
      excluded 646,042 papers, even in the benchmark.

    ## Later ingestion

    Keep the **old ML subset folder** and this **new remaining folder** separate. Their combined coverage
    is **3,215,242 canonical papers**, with no overlap. Paper identity is the ID in each chunk's `.ids.json`,
    not the chunk number. All settings describing the embedding space match, but selection fingerprints
    deliberately differ. A later ingestion step can extend the Qwen collection and enable all-arXiv
    searching after verifying these new chunks. This notebook itself does not change the local interface.

    Internet is used for pip and Hugging Face model/tokenizer downloads. Encoding runs on your Kaggle
    GPUs; it uses no paid embedding API and does not upload paper text to an inference service.
    ''').strip()+'\n'
    for i,cell in enumerate(cells):
        if cell['cell_type']=='code':
            cell['execution_count']=None;cell['outputs']=[]
            if not cell['source'].startswith('%pip'):compile(cell['source'],f'remaining-cell-{i}','exec')
    nb['metadata']['colab']['name']=NAME
    target=ROOT/NAME;target.write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n')
    print(target);return target

if __name__=='__main__':build()
