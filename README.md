# Hybrid Semantic Search for Scientific Literature Discovery

A local search engine for arXiv titles and abstracts. It combines **BM25S keyword search** and **Qwen3 semantic search** with **Reciprocal Rank Fusion (RRF)**. It also supports exact-title and author lookup, subject and year filters, date sorting, and optional Gemini query reformulation.

The evaluated corpus contained **3,215,242 unique papers**. This repository contains the source code, notebooks, tests, and selected benchmark summaries. Two small Qwen run manifests record the original encoder settings and support the tests. You supply the corpus, generated indexes, embedding chunks or Qdrant backups, and cached model weights locally.

## How it works

```mermaid
flowchart LR
    Q[Research query and filters] --> B[BM25S keyword retrieval]
    Q --> E[CPU query encoder]
    E --> D[Qdrant vector retrieval]
    B --> F[RRF hybrid ranking]
    D --> F
    B --> M[Attach paper metadata from SQLite]
    D --> M
    F --> M
    M --> U[Show keyword, dense and hybrid results]
```

- **Offline preparation.** BM25S indexes titles and abstracts with English stemming and extra title weight. GPU notebooks compute paper embeddings in resumable chunks. Verification checks paper IDs and chunk integrity before loading vectors into model-specific Qdrant collections.
- **Live search.** FastAPI embeds each query on CPU. Qdrant finds nearby vectors, and RRF combines the two candidate lists by rank. SQLite supplies paper details, lookup indexes, and the evaluation store.
- **Optional Gemini assistance.** Gemini reformulates a query after the original results arrive. The app searches the dense index again and fuses those hits with the original BM25S candidates. Standard retrieval and lookup run locally once the indexes and models are ready. Using Gemini sends the query to Google's API.

## Run locally

### 1. Set up the Python environment

The project environment used Python 3.14.9. Install the application requirements and the additional runtime packages in a virtual environment.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-evaluation.txt torch numpy scipy PyStemmer
python -m pip check
```

### 2. Prepare or restore the local search data

| Local prerequisite | How to prepare it |
|---|---|
| `datasets/arxiv-metadata-oai-snapshot.json` | Obtain the arXiv metadata snapshot in JSON Lines format. Use the same snapshot for every indexing and embedding job. |
| `datasets/bm25s_index_full/` | Run [BM25S indexing](bm25s_indexing.ipynb). Keep the saved row-to-paper map with the index. |
| `datasets/papers.sqlite3` and `arxiv_specter2_full` | Follow the [metadata and SPECTER2 ingestion guide](reports/INGESTION.md). The current service checks this Qdrant collection during startup. |
| Qwen embeddings and `arxiv_qwen3_full` | Run the [ML subset notebook](qwen3_embedding_generation_ml_subset_2gpu.ipynb), then the [remaining corpus notebook](qwen3_embedding_generation_remaining_2gpu.ipynb). Follow the [Qwen verification and ingestion guide](reports/QWEN_FULL_INGESTION.md) for the output paths and manifests. |
| Local model cache | Cache the exact model revisions used for the paper vectors. The [SPECTER2 setup script](scripts/prepare_query_model.py) prepares its query encoder. The Qwen revision is recorded in its embedding manifest. |
| Running Qdrant | Start or restore the Qdrant service with the prepared collections. The default endpoint is `http://localhost:6333`. |

The full-corpus ingestion workflows target the project snapshot and verify expected paper counts and manifests. Restoring matching prepared artifacts avoids recomputing the corpus. Keep the Qwen ingestion receipts and both manifests when restoring the Qdrant volume. Full-corpus embedding generation was done on GPUs.

### 3. Start the backend

With a running Qdrant instance and the verified data in place:

```bash
SEARCH_DEFAULT_DENSE_MODEL=qwen3 .venv/bin/python -m uvicorn evaluation.backend:app --host 127.0.0.1 --port 8000
```

Use `SEARCH_DEFAULT_DENSE_MODEL=specter2` to warm up the SPECTER2 encoder. The [launcher](scripts/start_evaluation.sh) can also start an existing Docker container named `qdrant`. Set `QDRANT_URL` if the service is at a different address.

- [Search interface](http://127.0.0.1:8000/) for paper discovery and title or author lookup.
- [Evaluation lab](http://127.0.0.1:8000/lab) for saved runs, comparisons, and relevance judgments.
- [API documentation](http://127.0.0.1:8000/docs) for request schemas and interactive tests.

Optional Gemini setup uses a local copy of [`.env.example`](.env.example) named `.env.local`. Set `GEMINI_API_KEY` there. For a demo, try **Attention Is All You Need** in title or author mode, or **How can a robot learn by watching a person?** in research mode.

## Evaluation highlights

We evaluated **24 queries across 12 research topics**, with expert and natural-language phrasing for each topic. P@10 measures the proportion of relevant papers in the first ten results. nDCG@10 also rewards placing more relevant papers higher.

| Query group | Result |
|---|---|
| Natural-language baseline | Qwen dense reached **0.367 P@10**. BM25S reached **0.167**. |
| Expert baseline | BM25S + Qwen hybrid led with **0.858 P@10** and **0.838 nDCG@10**. |
| Natural-language Gemini experiment | Hybrid P@10 improved from **0.317 to 0.525**, including queries that fell back to the original ranking. |
| Expert Gemini experiment | Hybrid nDCG@10 moved from **0.838 to 0.812**. Reformulation stays optional. |

The benchmark used LLM relevance judgments on pooled titles and abstracts. It is a development benchmark over a fixed set of topics. Cross-encoder reranking remains an offline experiment.

[Baseline benchmark](evaluation/arxiv_benchmark_assessment_2026/evaluation_report.md) · [Gemini benchmark](evaluation/reformulation_24_2026/evaluation_report.md) · [Offline reranking](reports/assisted_reranker/evaluation_report.md)

## Code and checks

- [FastAPI backend](evaluation/backend.py) and [browser interface](evaluation/static/simple.html)
- [Embedding configuration](evaluation/dense_encoders.py), [fusion and metrics](evaluation/metrics.py), and [query reformulation](evaluation/query_reformulation.py)
- [Offline indexing and ingestion scripts](scripts) and [architecture diagrams](project_report/report_diagrams.md)

Run the tests with `.venv/bin/python -m unittest discover -s tests -q`. Once the prepared full system is running, use `.venv/bin/python scripts/smoke_project_release.py` for a live check.
