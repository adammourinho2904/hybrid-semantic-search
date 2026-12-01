# Query-side reformulation pilot

Eight fixed research needs, two query formulations each. Existing paper embeddings and the live retrieval API are unchanged. Results: [report](../../reports/query_rewrite_pilot/report.md).

The initial comparison contains original BM25, original dense, original hybrid, reformulated dense, and original BM25 fused with reformulated dense using the existing RRF function. A separate offline TinyBERT cross-encoder scores the latter's top 100 only after the predefined coverage gate passes. It scores the original question against each title/abstract; no known positives are injected. A posthoc reformulated-BM25 control distinguishes terminology effects from encoder-specific gains.

`queries.json` fixes original questions, reformulations, relevance facets, preselected source-paper answers, and conditional experiment gates before retrieval. Its frozen copy and hash are saved with the run. The questions and rewrites were author-designed, not collected independently from users. Primary-paper evidence confirms known answers, not independent human grading.

Candidate metrics cover only the preselected known-positive set, not exhaustive corpus recall. Top-five quality uses a shared, shuffled pool across all methods, with complete-abstract automated assessments and explicit reasons. The posthoc lexical control adds 24 papers to the initial 179-pair pool; existing labels were preserved. All 203 labels remain provisional and were not posted to the app's manual-judgment database.

Run from the project root with the API available:

```bash
# Existing cached requests are reused. Use a new output directory for new definitions.
.venv/bin/python scripts/run_query_rewrite_pilot.py collect
.venv/bin/python scripts/run_query_rewrite_pilot.py rerank
.venv/bin/python scripts/run_query_rewrite_pilot.py pool
# A fresh pool starts with blank labels and must be assessed before scoring.
.venv/bin/python scripts/score_query_rewrite_pilot.py
.venv/bin/python scripts/write_query_rewrite_report.py
```

The completed run has labels and provenance. Do not overwrite assessments when repeating collection. `assessment/judgments.blank.csv` and `assessment/judgments.pre_control.csv` preserve the original blank sheet and the pre-control labeled sheet. Exact rerun rankings may drift with model revisions or index state; create a new run for a changed configuration.

[Draft reformulation prompt](rewrite_prompt.md) is a proposal for a future runtime rewriter. The pilot measured hand-authored formulations, so it does not measure rewrite accuracy, latency or cost of an actual LLM service. No rewriting or reranking feature was enabled in the app by this experiment.
