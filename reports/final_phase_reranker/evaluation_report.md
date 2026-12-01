# Cross-encoder viability on the local CPU

Controlled experiment: each reranker reorders exactly the same 20 papers from the frozen Qwen-hybrid ranking for each of 24 queries. No new retrieval, query rewriting, title promotion, or judgment generation. All candidate papers already have provisional AI title/abstract relevance grades. These are development-set diagnostics, not a new held-out test or human ground truth.

The candidate set is fixed, so Recall@20 and candidate coverage cannot improve here. This tests ordering only; it does not establish the benefit of reranking 50/100 candidates. The reranker reads the original query and title+abstract, truncated to a joint 512 tokens. All models run CPU float32, four Torch threads, batch size eight.

## Natural

| Method | P@10 | nDCG@10 | MRR@10 | Pooled R@20 | MAP@10 |
|---|---:|---:|---:|---:|---:|
| bm25 | 0.167 | 0.233 | 0.419 | 0.266 | 0.067 |
| qwen | 0.367 | 0.515 | 0.530 | 0.684 | 0.263 |
| hybrid_qwen | 0.317 | 0.507 | 0.553 | 0.516 | 0.201 |
| tinybert_l2 | 0.308 | 0.478 | 0.608 | 0.516 | 0.261 |
| minilm_l6 | 0.325 | 0.545 | 0.651 | 0.516 | 0.300 |
| bge_base | 0.342 | 0.531 | 0.600 | 0.516 | 0.220 |
## Expert

| Method | P@10 | nDCG@10 | MRR@10 | Pooled R@20 | MAP@10 |
|---|---:|---:|---:|---:|---:|
| bm25 | 0.775 | 0.765 | 1.000 | 0.555 | 0.325 |
| qwen | 0.800 | 0.787 | 1.000 | 0.589 | 0.331 |
| hybrid_qwen | 0.858 | 0.838 | 1.000 | 0.612 | 0.376 |
| tinybert_l2 | 0.825 | 0.805 | 1.000 | 0.612 | 0.345 |
| minilm_l6 | 0.833 | 0.816 | 1.000 | 0.612 | 0.375 |
| bge_base | 0.850 | 0.848 | 1.000 | 0.612 | 0.379 |
## All

| Method | P@10 | nDCG@10 | MRR@10 | Pooled R@20 | MAP@10 |
|---|---:|---:|---:|---:|---:|
| bm25 | 0.471 | 0.499 | 0.710 | 0.411 | 0.196 |
| qwen | 0.583 | 0.651 | 0.765 | 0.637 | 0.297 |
| hybrid_qwen | 0.588 | 0.673 | 0.776 | 0.564 | 0.288 |
| tinybert_l2 | 0.567 | 0.641 | 0.804 | 0.564 | 0.303 |
| minilm_l6 | 0.579 | 0.681 | 0.825 | 0.564 | 0.338 |
| bge_base | 0.596 | 0.689 | 0.800 | 0.564 | 0.300 |

## Warm reranking latency

Additional to retrieval; excludes model loading, metadata fetching, and HTTP. Three repeats per query when repeats=3. Baseline retrieval timings in the older report were measured on a different run and must not be added as an end-to-end measured result.

| Model | Revision | Observations | Median ms | P95 ms | Load + warmup ms |
|---|---|---:|---:|---:|---:|
| tinybert_l2 | 81d1926f67cb8eee2c2be17ca9f793c7c3bd20cc | 72 | 187.9 | 226.1 | 7962.4 |
| minilm_l6 | 233902d25c440f23af6f7d6e94d2946bac0bee0a | 72 | 1474.9 | 1719.8 | 2695.8 |
| bge_base | 2cfc18c9415c912f9d8155881c133215df768a70 | 24 | 10194.1 | 11711.1 | 2909.5 |

## Paired deltas versus unchanged Qwen hybrid

12-topic paired percentile bootstrap, 10,000 resamples, seed 42. E/N remain together in the combined view. No multiplicity-adjusted significance claims.

| Wording | Model | Metric | Delta | 95% CI |
|---|---|---|---:|---|
| natural | tinybert_l2 | P@10 | -0.008 | [-0.075, +0.058] |
| natural | tinybert_l2 | nDCG@10 | -0.030 | [-0.154, +0.096] |
| natural | tinybert_l2 | RR@10 | +0.055 | [-0.225, +0.319] |
| natural | minilm_l6 | P@10 | +0.008 | [-0.050, +0.058] |
| natural | minilm_l6 | nDCG@10 | +0.038 | [-0.084, +0.154] |
| natural | minilm_l6 | RR@10 | +0.098 | [-0.185, +0.363] |
| natural | bge_base | P@10 | +0.025 | [-0.017, +0.067] |
| natural | bge_base | nDCG@10 | +0.024 | [-0.031, +0.080] |
| natural | bge_base | RR@10 | +0.048 | [-0.098, +0.193] |
| expert | tinybert_l2 | P@10 | -0.033 | [-0.058, -0.008] |
| expert | tinybert_l2 | nDCG@10 | -0.032 | [-0.071, -0.004] |
| expert | tinybert_l2 | RR@10 | +0.000 | [+0.000, +0.000] |
| expert | minilm_l6 | P@10 | -0.025 | [-0.075, +0.025] |
| expert | minilm_l6 | nDCG@10 | -0.021 | [-0.077, +0.030] |
| expert | minilm_l6 | RR@10 | +0.000 | [+0.000, +0.000] |
| expert | bge_base | P@10 | -0.008 | [-0.075, +0.050] |
| expert | bge_base | nDCG@10 | +0.010 | [-0.045, +0.052] |
| expert | bge_base | RR@10 | +0.000 | [+0.000, +0.000] |
| all | tinybert_l2 | P@10 | -0.021 | [-0.046, +0.004] |
| all | tinybert_l2 | nDCG@10 | -0.031 | [-0.083, +0.018] |
| all | tinybert_l2 | RR@10 | +0.027 | [-0.113, +0.159] |
| all | minilm_l6 | P@10 | -0.008 | [-0.042, +0.025] |
| all | minilm_l6 | nDCG@10 | +0.008 | [-0.044, +0.058] |
| all | minilm_l6 | RR@10 | +0.049 | [-0.093, +0.181] |
| all | bge_base | P@10 | +0.008 | [-0.025, +0.042] |
| all | bge_base | nDCG@10 | +0.017 | [-0.016, +0.049] |
| all | bge_base | RR@10 | +0.024 | [-0.049, +0.096] |

## Interpretation limits

- Scores use the existing complete judged pool as the nDCG/recall denominator; only the hybrid top20 candidates are reranked.
- All returned candidates are judged; no unknown paper was assigned grade 0.
- Thresholds1/2/3 and cutoffs 1/5/10/20 are exported in the JSON files.
- Model scores are raw logits, not calibrated probabilities.
- Original benchmark artifacts remain unchanged, verified by SHA-256.
- Compare quality and measured latency before enabling a reranker by default.

## Deployment recommendation

Keep the original Qwen hybrid as the default. BGE base is functional but its approximately ten-second median extra CPU cost for twenty candidates is hard to justify for its small observed nDCG gain. MiniLM-L6 is viable as an optional refinement: it costs approximately 1.5 seconds and improves natural-query nDCG/first-hit ranking here, but loses some expert-query precision. The combined nDCG improvements for both include zero in their paired intervals. TinyBERT is fast but reduces combined nDCG. No reranker is established as universally better by these provisional development-set results.

BGE uses one retained warm observation per query (24), including the first two queries measured in the initial three-repeat pilot; the full initial pilot is preserved separately. MiniLM and TinyBERT use three repeats per query (72 each). P95 values from these small samples are descriptive.

Reproduce with `scripts/benchmark_rerankers.py collect --model <name> --repeats <n>`, then `report`. Use repeats=1 for the saved BGE run and repeats=3 for the other saved runs. Do not run model benchmarks simultaneously.

Model references: [BGE base](https://huggingface.co/BAAI/bge-reranker-base), [MiniLM-L6 cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2). These are pair-scoring models; they do not replace document embeddings.
