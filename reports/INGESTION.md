# SPECTER2 ingestion

The saved BM25S index stays separate. The Qdrant collection is `arxiv_specter2_full` at localhost:6333 (HTTP) / localhost:6334 (gRPC), in the existing `qdrant` Docker container and its persistent `qdrant_storage` volume. The older `arxiv_cs` collection is preserved.

- 768-dimensional cosine vectors, stored as float16 on disk.
- HNSW graph on disk, m=16, ef_construct=100, at most two indexing threads per graph and one concurrent optimization.
- Stable UUIDv5 IDs derived from arXiv IDs; reruns overwrite the same points safely.
- One canonical vector per arXiv ID: the final occurrence in source order wins. Original embedding files are untouched.
- Minimal payload: arXiv ID, category array, submission date/year, update date and source chunk. Filter fields are indexed.
- Full titles, abstracts, authors and original dates are in `datasets/papers.sqlite3`, table `papers`, keyed by `doc_id`.
- Uploads are bounded to batches of 512 vectors. Each chunk is checksum-verified before uploading and checked by an exact filtered count before checkpointing.
- HNSW construction is disabled during bulk upload and enabled afterward. Index construction may continue after upload completes.

Resume from the project root:

```bash
.venv/bin/python scripts/ingest_specter.py
```

Progress: `reports/ingestion.log` and `reports/qdrant_ingestion_checkpoint.json`.
Final checks and results: `reports/qdrant_ingestion.json`.
Source integrity and alignment audit: `reports/specter_verification.json`.

The final ingestion report confirms exact point count, a vector retrieval sample from every chunk, and an exact filtered nearest-neighbor smoke test. These are ingestion checks, not a judged search-relevance evaluation.
