# Full Qwen ingestion and testing interface

All **3,215,242 unique arXiv papers** are uploaded and verified in the separate Qdrant collection **`arxiv_qwen3_full`**.

- Earlier ML subset: **646,042 papers**, 65 chunks.
- New remainder in `datasets/qwen_full`: **2,569,200 papers**, 257 chunks.
- Combined coverage is exhaustive and disjoint against the canonical metadata database. Every paper's ID, source position, normalized title/abstract, authors, categories, dates and embedding-text hash was checked. Every chunk's checksums, vector dimensions, finiteness and normalization passed.
- Both runs use `Qwen/Qwen3-Embedding-0.6B`, revision `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`, 1,024 dimensions and the same document/query format, 1,024-token limit and pooling/normalization contract.
- Six newly encoded remainder samples matched saved GPU vectors with minimum cosine **0.999997854**.
- One stored vector per chunk was checked after upload: **322 samples**, minimum cosine **0.999999961**.
- Upload and stored-vector verification took approximately **7.9 minutes**. Local verification did not modify embedding files.

## Use the interface

Open http://127.0.0.1:8000/ and refresh any older tab. The defaults are **Qwen3 · 0.6B** and **All arXiv**. Compare BM25S, Qwen dense retrieval and RRF hybrid on the same selected corpus. The **ML subset · 2012+** remains selectable for comparisons against earlier evaluation runs. Switch the dense model to **SPECTER2** to test that encoder.

All ten displayed papers per method have full metadata and abstracts. The existing pooled grading, saved runs, benchmark summary and CSV/JSON exports remain available. Existing saved runs and judgments were preserved.

Only one query encoder is resident at a time; switching model adds a separate loading time. Queries run locally on CPU. The launcher now defaults to `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`, so cached model and adapter loads avoid Hub network checks. Opening an arXiv paper link still uses the internet.

## Indexing status

At the latest check, Qdrant status was **yellow**, with **0 HNSW-indexed vectors** out of **3,215,242 stored/searchable points**, optimizer status `ok`. Background HNSW construction is enabled with one indexing thread. Search already works by scanning unindexed segments where necessary. Timings and approximate rankings during index construction are provisional; these are not final relevance benchmarks.

The interface displays live indexing status. Terminal inspection:

```bash
curl -s http://127.0.0.1:6333/collections/arxiv_qwen3_full | python3 -m json.tool
```

## Validation and restart

- **44 automated tests passed**, including full-collection routing and rejection of partial/mismatched ingestion receipts.
- JavaScript syntax validation and `pip check` passed.
- Live API checks passed for Qwen/All arXiv, Qwen/ML subset, SPECTER/All arXiv, and switching back to Qwen. Every method returned at least ten candidates and complete top-ten metadata. All subset results satisfied the same category/year constraints.
- The full-corpus Qwen physics smoke query retrieved non-ML papers, including legacy arXiv IDs.
- CSV metrics and summary endpoints passed live checks.
- Original `arxiv_specter2_full` (3,215,242 points) and `arxiv_qwen3_ml_2012_plus` (646,042 points) collections remain intact.

Restart from the project directory with `bash scripts/start_evaluation.sh`.

Audit artifacts: `qwen_full_verification.json`, `qwen_full_encoder_alignment.json`, `qwen_full_ingestion.json`, `qwen_full_interface_checks.json`, `qwen_full_tests.log`. Interrupted uploads can resume using `scripts/ingest_qwen_full.py ingest` and its per-source, per-chunk checkpoint.
