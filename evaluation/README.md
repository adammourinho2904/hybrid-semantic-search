# Local arXiv Search Lab

Open http://127.0.0.1:8000 for the simple search interface, or http://127.0.0.1:8000/lab for the full evaluation interface, after starting the service from the project root:

```bash
./scripts/start_evaluation.sh
```

The launcher starts the existing `qdrant` container if necessary and runs one FastAPI worker. Keep the terminal running. The query encoder and BM25 index load once; the page shows when they are ready. No GPU or Hugging Face secret is required. The first model download requires internet access; subsequent starts use the Hugging Face cache.

## Workflow

1. Enter a research query. Optionally define relevance criteria before searching.
2. Set the displayed cutoff and candidate depth. Choose **All arXiv** or **ML subset · 2012+**. The same selected canonical corpus is used by keyword and semantic retrieval.
3. Compare methods. Each run saves the configuration, rankings, timing breakdown, model revision, and Qdrant indexing status.
4. Use **Judge pooled papers** to grade the shuffled union of the displayed results without retrieval-method labels. Expand abstracts before judging. Grades: 0 irrelevant, 1 background, 2 useful, 3 direct answer. Reset removes a grade; it is not equivalent to grade 0.
5. Inspect **Compare rankings** and the metrics table. Judgments are shared across runs with the same normalized query and relevance criteria. Changing the criteria creates a separate judgment set.
6. Reopen runs in the sidebar (also available on narrow screens). Open **Benchmark summary** for macro averages grouped by identical configurations, using the latest run per query. Export all runs and qrels as JSON or all per-run metrics as CSV. Export recomputes metrics from current judgments.

For a meaningful benchmark, use multiple query types, judge the pooled results consistently, and reserve held-out queries before tuning RRF. No generated relevance labels are included. The saved federated-learning run is a smoke-test example with all judgments cleared.

### ML subset test

The **Search corpus** selector restricts retrieval to papers with at least one of `cs.CV`, `cs.LG`, `cs.CL`, `cs.AI`, `cs.NE`, `cs.RO` and an initial submission year of 2012 or later. These match searchthearxiv's category/year rules; local snapshot contents can differ. This uses existing SPECTER vectors: Qdrant applies an indexed payload filter before selecting neighbors. BM25 uses a matching canonical document mask, retaining full-corpus IDF statistics (it is not a newly trained subset BM25 index). Hybrid fuses the restricted branches.

The first subset request builds and caches a BM25 mask from read-only canonical metadata; this preparation is reported as `corpus_setup_ms` outside retrieval component timings. Subsequent subset requests reuse the mask. The API default remains `all`, and saved runs and benchmark groups record their corpus. Old runs without a corpus field are treated as `all`. Relevance judgments remain shared by query/intent, so pooled recall can include previously judged relevant papers outside a particular subset.

For example, POST `/api/search` with `{"query":"learning visual features without any labels","corpus":"ml_2012_plus","top_k":10}`. In the interface select **Compare rankings** and read the **SPECTER2** column for dense results.

## Metrics

- nDCG@k: graded gain `2**grade - 1`, logarithmic rank discount, ideal order over all judged papers for this query. Undefined when ideal gain is zero.
- P@k: number of grade 2–3 papers in the first k results divided by k. Missing results do not shrink the denominator.
- MRR@k: reciprocal rank of the first grade 2–3 paper in the displayed cutoff. This is a per-query reciprocal rank; average across queries for a benchmark MRR.
- Pooled recall@k: relevant papers in the first k divided by all known grade 2–3 papers for that query. It is NOT exhaustive corpus recall.
- Candidate pooled recall: relevant papers found anywhere in that method's candidate list divided by known relevant papers. Hybrid uses the union of the two branches; its candidate count can be larger and is displayed alongside the score.
- Judgment coverage: judged/returned papers at the cutoff. Unjudged papers count as zero for provisional scores and are clearly marked. An empty relevant denominator is reported as undefined, not fabricated as zero.

The CSV contains one row per run/method. Filter by matching configurations and use one run per query when calculating macro quality averages. Repeated runs are useful for latency measurements, but avoid treating repeated queries as independent relevance examples.

## Timing and indexing

Model loading and an initial warm-up are outside timed requests. Every search re-encodes its query; query embeddings are not cached. BM25 includes tokenization. Semantic latency includes encoding plus Qdrant retrieval. Hybrid latency is the sequential sum of both branches and RRF. Metadata hydration and total comparison time are recorded separately. The three results share the measured branch executions; they are not independently repeated latency benchmarks. No p95 is claimed from one search.

Qdrant's index status is shown live and saved with each run. During HNSW construction the collection may be yellow and search may scan unindexed segments. Timings and approximate search results can change as indexing completes. Use the exact-search control as a reference, then rerun a fixed query set after indexing is green for final comparisons.

## Data and dependencies

- BM25: `datasets/bm25s_index_full`, loaded with memory mapping. A canonical mask excludes the 93 duplicate source occurrences, matching the dense corpus's final-occurrence policy.
- Qdrant: `arxiv_specter2_full` on localhost:6333. SPECTER2 base plus **adhoc-query adapter** encodes short text on CPU (four PyTorch threads by default, configurable with `SEARCH_CPU_THREADS`).
- Paper metadata: `datasets/papers.sqlite3`, read-only to the app.
- Runs, query definitions, judgments: `datasets/search_evaluation.sqlite3` (WAL).
- Server log: `reports/evaluation_server.log`.
- Dependencies: `requirements-evaluation.txt`; existing Torch, NumPy, SciPy, and PyStemmer are reused. MiniLM's old `arxiv_cs` collection has been removed. The interface uses Transformers directly and does not require Sentence Transformers; older notebooks and embedding artifacts remain as history.

The app binds only to localhost and does not publish the corpus or judgments. A single search at a time avoids CPU contention. Cross-encoder experiments are retained as research history and are excluded from live searches.

## Qwen testing

Choose **Qwen3 · 0.6B** in the Dense model selector, enter a question, and use **Compare rankings**. The columns are BM25, Qwen3, and their RRF hybrid. Qwen supports all 3,215,242 canonical papers after the verified full ingestion receipt is present. Both models can also search the same 646,042-paper ML subset; sparse and dense eligibility always match. Switch to SPECTER2 for the same-subset comparison; the query and judgments remain available. Old saved runs retain their SPECTER labels.

Full Qwen vectors live in `arxiv_qwen3_full` (1024-dimensional cosine, float16, disk-backed vectors and HNSW). The earlier `arxiv_qwen3_ml_2012_plus` collection is preserved and remains a fallback until full ingestion completes. `reports/qwen_full_verification.json` audits both complementary runs and every metadata row; `reports/qwen_full_encoder_alignment.json` checks fresh local vectors; `reports/qwen_full_ingestion.json` confirms all uploads and stored-vector samples before full-corpus routing is enabled. `reports/qwen_verification.json` records every-row canonical metadata checks, source/hash/ID-order verification, and all chunk checksums. `reports/qwen_ingestion.json` records upload and stored-vector checks. Uploaded files are never modified. The SPECTER collection remains available.

The CPU query encoder uses the exact model revision, query instruction, token limit, pooling and normalization from the generation manifest. CPU inference is float32; the original document generation used float16. The question itself is not rewritten. The local model must be cached before Qwen is loaded. Only one encoder is resident at a time to limit memory; first-use loading/warm-up is reported separately as `encoder_load_ms` and excluded from retrieval component timings. The launcher preloads Qwen when its ingestion report exists; override with `SEARCH_DEFAULT_DENSE_MODEL=specter2` if desired. The API default remains SPECTER2 for backward compatibility; to search Qwen POST `{"query":"your question","dense_model":"qwen3","corpus":"all","top_k":10}`.

The UI defaults to Qwen/All arXiv when full ingestion is verified, with the ML subset still selectable. Metrics CSV and macro summaries retain the selected model and corpus; historical runs without a model field are treated as SPECTER2. During HNSW building the UI shows indexing status and allows searching, but latency and approximate-result stability are provisional until indexing is complete.

Keep the pinned Transformers 4.57.6 / Hugging Face Hub 0.36.2 / Tokenizers 0.22.2 versions for the SPECTER adapter. If Sentence Transformers is installed for notebooks, version 5.1.2 is compatible; version 6 requires Transformers 5 and conflicts with this adapter. Restart kernels and the server after dependency changes.

## Verification

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m pip check
```

Tests cover hand-calculated nDCG, fixed precision denominators, unjudged results, empty recall denominators, and duplicate/zero-weight RRF behavior. Live browser checks also exercised all three retrievers, shared grade updates, reset, saved runs, and exports.

The launcher enables `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` by default so cached tokenizer/adapter loads do not check the Hub. Download missing models separately before launching; deliberate online loading can override these variables with `0`. Queries and search run locally.

## Minimal presentation interface

Open http://127.0.0.1:8000/ after running the same launcher above.
The original Search Lab is preserved at `/lab`. The simple page contains a query box and
a hybrid result list, selectable semantic/keyword lists, and an optional side-by-side comparison with paper links and expandable abstracts. Choose Qwen3 or
SPECTER2 and 5, 10, 20, or 30 results per method. It searches all arXiv, with the API's default candidate depth and fusion/search
settings. It calls the same `/api/search` endpoint, so searches are saved in the
existing history. There are no subset, tuning, or reranking controls in the main frontend.

## Exact paper-title lookup

The main interface displays normalized exact-title matches above the three independent
retrieval rankings. Matching ignores case, Unicode compatibility differences,
punctuation, and repeated whitespace; it keeps all words, their order, and diacritics.
It is not prefix/fuzzy/semantic title search. Multiple papers with the same normalized
title are returned separately. For example, `"attention is all you need"` finds
`1706.03762`. Exact matches are not promoted into BM25/dense/RRF lists, so those
comparisons retain their original meaning.

`datasets/title_lookup.sqlite3` is a generated sidecar over the canonical paper
metadata. It contains an indexed normalized-title column and matched-subset eligibility.
The canonical `papers.sqlite3` is never modified. Startup builds the sidecar if absent
or stale; rebuild explicitly with `.venv/bin/python scripts/build_title_index.py`.
Source identity uses path, size, and nanosecond modification time plus normalization
version. Regenerate the index after replacing/restoring the corpus; this signature is
an invalidation check, not a cryptographic content proof.

`GET /api/title-lookup?query=Attention%20Is%20All%20You%20Need` works independently of
vector-engine readiness after the title index is ready. The minimal page checks it
before running the full comparison. `POST /api/search` also returns `title_matches`;
set `title_lookup:false` to disable that extra lookup. Subset requests enforce the
same original-submission year/category rules as the other methods.

## Author-name lookup and the redesigned frontend

The main interface has **Research question** and **Title or author** modes.
Research mode preserves BM25S, dense, and RRF retrieval, with a default hybrid list
and a comparison view. Dedicated title/author modes use metadata indexes directly
and do not load or invoke a query encoder. Model and result-count controls remain;
there is no cross-encoder option in the current application.

`GET /api/lookup?query=Ashish%20Vaswani&mode=author&limit=10` returns name-matched
papers and the matched individual author names. `mode=title` performs normalized
exact-title lookup; `mode=auto` searches both titles and author names, places exact-title matches first, and caps the combined deduplicated result set at the requested limit. Limits 1–30
are supported. These lookups work independently of vector-engine readiness once
their metadata indexes are ready. Research responses also contain separate
`author_matches` and `title_matches`, without promoting matches into the three
retrieval rankings. Set `author_lookup:false` to disable the research-side author
lookup when benchmarking retrieval alone.

The generated `datasets/author_lookup.sqlite3` uses FTS5 and the source snapshot's
`authors_parsed` records. It resolves final source occurrences and checks canonical
IDs and positions before publication. Query words must match a single author's
parsed name, preventing accidental matches across coauthors. Full names, surnames,
reversed name order, initials with a surname, and accent-insensitive queries are
supported. Arbitrary misspellings and surname prefixes are not fuzzy-matched.
Name matching is not verified person identification; different researchers can
share a name. Results are ordered by newest submission year, with a bounded
1,000 lexical candidate check and the requested result limit, not a total count.

Build the sidecar explicitly if needed:

```bash
.venv/bin/python scripts/build_author_index.py
```

Startup reuses valid sidecars and rebuilds missing/stale ones. Author-index validity
tracks source snapshot and canonical SQLite path/size/mtime plus schema version.
The source files, embeddings, BM25S index, and Qdrant collections are unchanged.

## Historical reranker research

`evaluation/reranker.py`, its preparation/benchmark scripts, and
`reports/final_phase_reranker/` are retained to reproduce the earlier experiment.
The live backend does not import/load a reranker and rejects `rerank:true`.
Previously saved experimental runs remain readable in the evaluation lab as
history. Current searches always return the three original retrieval methods.

## Filters, sorting, recency, and Gemini reformulation

The Atlas home page has a **Refine your search** panel. Select an arXiv category, inclusive submission-year bounds, and relevance/newest/oldest ordering, then press **Search papers**. Category membership includes secondary categories. Dates refer to first submission, not last update. Research date sorting orders the retrieved candidate pool (100 per retriever by default), rather than finding every matching paper in the entire collection. Title/author lookup applies its filters and date ordering before its result limit.

Filters apply before candidate selection: BM25S receives a canonical source-position mask; Qdrant receives matching payload conditions. BM25 IDF remains the existing full-corpus IDF. The generated `datasets/search_filters.sqlite3` sidecar is built from canonical metadata; source papers and embedding files are unchanged. At most four extra BM25 filter masks remain cached.

**Recency boost** is off by default and available only with relevance sorting. Hybrid RRF scores are multiplied by `1 + 0.15 * 2**(-age_years / 5)`, with nonnegative age from original submission date. Unknown dates receive factor 1. Keyword and semantic scores remain unchanged. Original RRF scores, boost factors, raw candidate rankings, and a UTC ranking reference time are saved for audit. The API also accepts `recency_strength` (0–0.5) and `recency_half_life` (1–30 years). Newest/oldest ordering with a requested recency boost returns a validation error; the UI turns the boost off automatically.

### Enable Gemini locally

From the project directory, run:

```bash
.venv/bin/python scripts/configure_gemini.py
```

Paste your key at the hidden prompt. It is saved in ignored `.env.local` with owner-only permissions. Do not paste the key into JavaScript or a notebook. The server detects this configuration without restarting; refresh the page or wait for its next 15-second status poll. `.env.example` documents the optional `GEMINI_MODEL` and `GEMINI_TIMEOUT_SECONDS` settings. Environment variables take precedence over the file.

Gemini is optional and initially off. Only an opted-in research question is sent to Google, along with the fixed rewriting prompt. Free-tier inputs may be used to improve Google products. Title/author lookup never calls Gemini; an exact title match skips it. The current model setting is `gemini-3.1-flash-lite`, with a three-second deadline, no interactive retries, and a single concurrent provider worker. This implementation uses the standard-library HTTP client and does not change the embedding dependencies.

The original search appears first. A valid changed rewrite produces a separate **AI-assisted hybrid** list: original BM25 candidates plus dense retrieval for the rewritten question, using the same model, filters, fusion parameters, sorting, and recency settings. Original three rankings and history remain intact. The user can inspect the rewrite, edit it in the search box, and rerun. Missing keys, quota/provider errors, invalid JSON, unchanged queries, numeric-constraint failures, and timeout leave the original results available. Structured output and literal checks cannot guarantee semantic equivalence.

Valid outputs are cached in `datasets/query_reformulations.sqlite3` for 30 days, up to 10,000 entries. Provenance includes prompt version/hash, configured and returned model version, token usage when available, latency, and cache-hit status. The key is sent only in the provider HTTP header and is excluded from API responses and saved runs.

Additional endpoints:

- `GET /api/filter-options`: category counts and available submission years.
- `POST /api/search`: `year_min`, `year_max`, `categories` (up to ten codes, OR within categories), `sort`, and recency options.
- `GET /api/lookup`: equivalent years, comma-separated `categories`, and `sort`.
- `POST /api/reformulate-search`: JSON `{"run_id":"<original saved run>"}`. Returns `rewritten` with a separate saved run, or `unchanged`/`skipped`/`fallback` with a reason.

The legacy evaluation lab remains at `/lab`. Default requests still produce the original three methods. Historical exports support both old runs and new AI-assisted runs.
