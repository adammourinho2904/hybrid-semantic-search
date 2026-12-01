# MiniLM-L6 on Gemini-assisted hybrid search

MiniLM-L6 rescored the saved top 20 candidates for each of the 24 benchmarks using the original query and each paper's title and abstract. Five Gemini fallback queries used their original hybrid lists. All candidates had existing AI relevance grades.

| Wording | P@10 before → after | nDCG@10 before → after | MRR@10 before → after |
|---|---:|---:|---:|
| Natural | 0.525 → 0.450 | 0.558 → 0.503 | 0.792 → 0.693 |
| Expert | 0.867 → 0.825 | 0.812 → 0.806 | 1.000 → 1.000 |
| All | 0.696 → 0.638 | 0.685 → 0.655 | 0.896 → 0.847 |

Combined nDCG@10 changed by −0.031, with a 95% topic-bootstrap interval of [−0.073, +0.008]. Pooled recall at 20 was 0.555 for both rankings because the candidate sets were fixed. Warm reranking took 4.80 seconds median and 5.81 seconds p95 across 48 observations on the i5-1335U with four Torch threads. The local app was running during part of the benchmark. Times cover the reranking stage.

**Decision:** Keep MiniLM-L6 as an offline experiment. The observed precision and ranking declines and added CPU time give no reason to expose it in the app. This result applies to the tested model, candidate depth and existing 12-topic development set.

See results.json for scores, timings and ranked IDs. Reproduce with `.venv/bin/python scripts/benchmark_assisted_reranker.py`.
