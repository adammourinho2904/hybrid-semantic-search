# Gemini reformulation evaluation — existing 24-query benchmark

**Completed all 24 existing queries against the current production reformulation system. No quota exhaustion occurred and no key rotation was used.** These are provisional AI-judged development-set results, not independent human ground truth.

## Findings and recommendation

On this development set, reformulation improves natural-language retrieval substantially: dense P@10 rises from 0.367 to 0.650 and assisted-hybrid P@10 from 0.317 to 0.525, including all fallback queries. Natural dense nDCG@10 rises from 0.444 to 0.653; hybrid rises from 0.412 to 0.558. Natural dense P@10 wins/ties/losses are 6/4/2; hybrid is 8/4/0. Gains are uneven, not universal.

Expert queries already perform well. Expert dense P@10 falls from 0.800 to 0.767 and nDCG@10 from 0.787 to 0.748. Expert hybrid P@10 changes from 0.858 to 0.867, but nDCG@10 falls from 0.838 to 0.812, showing that a small precision increase does not guarantee better placement of the strongest papers.

Across all 24 queries, dense P@10 improves from 0.583 to 0.708 and hybrid from 0.588 to 0.696. Keep reformulation optional, show the exact rewrite, and preserve the original results. These findings support offering reformulation for conversational research needs; they do not support blindly rewriting expert terminology.

## Rewrite inspection and operational findings

- **G05E: clear meaning error.** The original `rank one model editing` became `methods for ranking model editing techniques`. Rank-one parameter updates and ranking techniques are different tasks. Shape validation accepted this; semantic fidelity is not guaranteed by valid JSON.
- **G11N: unsupported restriction.** The rewrite specifies submarine cables even though the original allows an ordinary long-distance internet cable. It also proposes particular sensing mechanisms. This may exclude valid terrestrial approaches.
- **G01N: interpretation risk.** The rewrite explicitly introduces over-smoothing into a question about distant-node information loss. This is a plausible related explanation, but can redirect retrieval toward a different graph-network limitation.
- **G09N: narrowing risk.** Vectorization is introduced as a requirement although the original asks for locating drawings and making structured searchable records; vectorization is one possible route, not the only one.
- **Validation fallbacks:** G02N and G10N were rejected by the literal negation guard. G02N contains `never ends`, which describes an unbounded conversation and is not a prohibition to preserve verbatim. The stored failure reason alone does not prove the provider changed the meaning; rejected raw responses are not retained.
- **Runtime fallbacks:** G02E and G08N hit the production three-second deadline; G04E returned `invalid_or_unavailable_response`. These attempts remained original-query results and were included in all end-to-end metrics.
- No prompt changes, manual rewrites, retries, key rotations, longer deadlines or new relevance-driven tuning were applied during this run. Any fixes should be a separately versioned experiment.

The next implementation improvement should preserve technical identifiers such as rank-one and avoid unjustified domain restrictions, while replacing the overly broad negation check with constraint-aware validation. Retest such changes separately; no backend behavior was modified as part of this evaluation.

## Setup

The 12 research topics each have expert (E) and natural (N) wording. All runs use the full 3,215,242-paper corpus, Qwen3, 100 candidates per retriever, HNSW ef 128, RRF k=60, equal weights, top 20, no filters, relevance sorting, recency off. Existing embeddings, retrieval implementation, rewrite prompt, validation guards and three-second deadline were unchanged during evaluation. Gemini receives only the original query and fixed system instruction, never anchors, benchmark topic descriptions, expected answers or relevance labels.

The original API search runs first; its stored run ID is passed to `/api/reformulate-search`. Rewritten-dense results are the actual saved assisted dense candidates. AI-assisted hybrid combines original BM25 candidates with rewritten dense candidates. For failures, both reformulated variants use their original counterparts, reflecting the deployed fallback. No rewritten-BM25 diagnostic was run.

## Completion and quota

| Outcome | Count |
|---|---:|
| rewritten | 19 |
| fallback | 5 |
| Fallback: timeout | 2 |
| Fallback: negation_not_preserved | 2 |
| Fallback: invalid_or_unavailable_response | 1 |

Successful provider outputs and provenance are in `rewrite_outcomes.json`; failed attempts were not retried or hand-corrected. All generated responses were saved/checkpointed. There were no unchanged responses among completed attempts.

## Primary end-to-end results

Binary relevance is grade ≥2; nDCG uses graded gains `2^grade−1`. Every returned top-20 paper has a judgment. Each table uses the same expanded pool for every method within a query. MRR is mean reciprocal rank, MAP is mean per-query pooled AP.

### Natural

| Method | P@10 | nDCG@10 | MRR@10 | Pooled R@20 | Pooled MAP@10 | Success@10 | Anchor hit@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| bm25 | 0.167 | 0.177 | 0.419 | 0.143 | 0.043 | 0.583 | 0.167 |
| qwen | 0.367 | 0.444 | 0.530 | 0.489 | 0.229 | 0.667 | 0.250 |
| hybrid_qwen | 0.317 | 0.412 | 0.553 | 0.354 | 0.152 | 0.833 | 0.417 |
| reformulated_qwen | 0.650 | 0.653 | 0.829 | 0.749 | 0.348 | 1.000 | 0.250 |
| reformulated_hybrid | 0.525 | 0.558 | 0.792 | 0.523 | 0.245 | 0.917 | 0.417 |

### Expert

| Method | P@10 | nDCG@10 | MRR@10 | Pooled R@20 | Pooled MAP@10 | Success@10 | Anchor hit@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| bm25 | 0.775 | 0.765 | 1.000 | 0.534 | 0.314 | 1.000 | 0.833 |
| qwen | 0.800 | 0.787 | 1.000 | 0.567 | 0.319 | 1.000 | 0.833 |
| hybrid_qwen | 0.858 | 0.838 | 1.000 | 0.589 | 0.364 | 1.000 | 0.917 |
| reformulated_qwen | 0.767 | 0.748 | 1.000 | 0.557 | 0.289 | 1.000 | 0.833 |
| reformulated_hybrid | 0.867 | 0.812 | 1.000 | 0.586 | 0.352 | 1.000 | 0.917 |

### All

| Method | P@10 | nDCG@10 | MRR@10 | Pooled R@20 | Pooled MAP@10 | Success@10 | Anchor hit@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| bm25 | 0.471 | 0.471 | 0.710 | 0.338 | 0.179 | 0.792 | 0.500 |
| qwen | 0.583 | 0.616 | 0.765 | 0.528 | 0.274 | 0.833 | 0.542 |
| hybrid_qwen | 0.588 | 0.625 | 0.776 | 0.471 | 0.258 | 0.917 | 0.667 |
| reformulated_qwen | 0.708 | 0.701 | 0.914 | 0.653 | 0.319 | 1.000 | 0.542 |
| reformulated_hybrid | 0.696 | 0.685 | 0.896 | 0.555 | 0.299 | 0.958 | 0.667 |

## Paired before/after differences

95% percentile bootstrap intervals resample 12 topics with E/N kept together in the combined view (10,000 samples, seed 42). These intervals reflect topic sampling, not uncertainty in AI labels.

| Wording | Comparison | Metric | Delta | 95% interval | Wins / ties / losses |
|---|---|---|---:|---|---|
| natural | reformulated_qwen vs qwen | P@10 | +0.283 | [+0.058, +0.525] | 6 / 4 / 2 |
| natural | reformulated_qwen vs qwen | nDCG@10 | +0.209 | [+0.023, +0.402] | 6 / 3 / 3 |
| natural | reformulated_qwen vs qwen | RR@10 | +0.299 | [+0.090, +0.535] | 5 / 7 / 0 |
| natural | reformulated_qwen vs qwen | pooled_Recall@20 | +0.260 | [+0.063, +0.478] | 6 / 5 / 1 |
| natural | reformulated_hybrid vs hybrid_qwen | P@10 | +0.208 | [+0.092, +0.342] | 8 / 4 / 0 |
| natural | reformulated_hybrid vs hybrid_qwen | nDCG@10 | +0.146 | [+0.055, +0.239] | 8 / 3 / 1 |
| natural | reformulated_hybrid vs hybrid_qwen | RR@10 | +0.239 | [+0.069, +0.433] | 5 / 7 / 0 |
| natural | reformulated_hybrid vs hybrid_qwen | pooled_Recall@20 | +0.169 | [+0.053, +0.280] | 8 / 3 / 1 |
| expert | reformulated_qwen vs qwen | P@10 | -0.033 | [-0.117, +0.033] | 1 / 8 / 3 |
| expert | reformulated_qwen vs qwen | nDCG@10 | -0.039 | [-0.121, +0.030] | 3 / 2 / 7 |
| expert | reformulated_qwen vs qwen | RR@10 | +0.000 | [+0.000, +0.000] | 0 / 12 / 0 |
| expert | reformulated_qwen vs qwen | pooled_Recall@20 | -0.009 | [-0.048, +0.027] | 2 / 7 / 3 |
| expert | reformulated_hybrid vs hybrid_qwen | P@10 | +0.008 | [-0.017, +0.033] | 2 / 9 / 1 |
| expert | reformulated_hybrid vs hybrid_qwen | nDCG@10 | -0.025 | [-0.082, +0.017] | 6 / 2 / 4 |
| expert | reformulated_hybrid vs hybrid_qwen | RR@10 | +0.000 | [+0.000, +0.000] | 0 / 12 / 0 |
| expert | reformulated_hybrid vs hybrid_qwen | pooled_Recall@20 | -0.003 | [-0.030, +0.021] | 2 / 8 / 2 |
| all | reformulated_qwen vs qwen | P@10 | +0.125 | [+0.008, +0.250] | 7 / 12 / 5 |
| all | reformulated_qwen vs qwen | nDCG@10 | +0.085 | [-0.016, +0.190] | 9 / 5 / 10 |
| all | reformulated_qwen vs qwen | RR@10 | +0.149 | [+0.045, +0.267] | 5 / 19 / 0 |
| all | reformulated_qwen vs qwen | pooled_Recall@20 | +0.125 | [+0.035, +0.225] | 8 / 12 / 4 |
| all | reformulated_hybrid vs hybrid_qwen | P@10 | +0.108 | [+0.046, +0.179] | 10 / 13 / 1 |
| all | reformulated_hybrid vs hybrid_qwen | nDCG@10 | +0.060 | [+0.010, +0.113] | 14 / 5 / 5 |
| all | reformulated_hybrid vs hybrid_qwen | RR@10 | +0.119 | [+0.035, +0.217] | 5 / 19 / 0 |
| all | reformulated_hybrid vs hybrid_qwen | pooled_Recall@20 | +0.083 | [+0.025, +0.141] | 10 / 11 / 3 |

## Query-level results and exact reformulations

P@10 and nDCG@10 below use original Qwen → reformulated Qwen and original hybrid → assisted hybrid respectively. Full metrics at every cutoff are exported separately.

| Query | Outcome | Dense P@10 | Hybrid P@10 | Dense nDCG@10 | Hybrid nDCG@10 |
|---|---|---:|---:|---:|---:|
| G01E | rewritten | 1.000 → 1.000 | 1.000 → 1.000 | 0.955 → 0.951 | 0.921 → 0.937 |
| G01N | rewritten | 0.000 → 1.000 | 0.000 → 0.500 | 0.121 → 0.892 | 0.103 → 0.447 |
| G02E | fallback: timeout | 0.700 → 0.700 | 1.000 → 1.000 | 0.503 → 0.503 | 0.667 → 0.667 |
| G02N | fallback: negation_not_preserved | 0.100 → 0.100 | 0.000 → 0.000 | 0.584 → 0.584 | 0.279 → 0.279 |
| G03E | rewritten | 0.800 → 0.800 | 0.900 → 0.900 | 0.732 → 0.733 | 0.828 → 0.832 |
| G03N | rewritten | 0.000 → 0.900 | 0.100 → 0.400 | 0.127 → 0.656 | 0.298 → 0.471 |
| G04E | fallback: invalid_or_unavailable_response | 1.000 → 1.000 | 1.000 → 1.000 | 1.000 → 1.000 | 1.000 → 1.000 |
| G04N | rewritten | 0.000 → 0.700 | 0.100 → 0.700 | 0.132 → 0.772 | 0.167 → 0.611 |
| G05E | rewritten | 1.000 → 0.900 | 0.800 → 0.900 | 0.818 → 0.773 | 0.678 → 0.705 |
| G05N | rewritten | 0.400 → 1.000 | 0.400 → 1.000 | 0.228 → 0.836 | 0.395 → 0.732 |
| G06E | rewritten | 0.400 → 0.300 | 0.500 → 0.400 | 0.680 → 0.528 | 0.731 → 0.580 |
| G06N | rewritten | 0.500 → 0.300 | 0.100 → 0.300 | 0.670 → 0.599 | 0.254 → 0.392 |
| G07E | rewritten | 0.800 → 1.000 | 0.900 → 1.000 | 0.775 → 0.955 | 0.897 → 0.958 |
| G07N | rewritten | 0.400 → 0.700 | 0.700 → 0.800 | 0.235 → 0.468 | 0.630 → 0.786 |
| G08E | rewritten | 1.000 → 1.000 | 1.000 → 1.000 | 0.776 → 0.822 | 0.955 → 0.962 |
| G08N | fallback: timeout | 0.900 → 0.900 | 0.700 → 0.700 | 0.598 → 0.598 | 0.523 → 0.523 |
| G09E | rewritten | 0.500 → 0.500 | 0.700 → 0.700 | 0.739 → 0.726 | 0.880 → 0.899 |
| G09N | rewritten | 0.500 → 0.500 | 0.400 → 0.400 | 0.818 → 0.706 | 0.583 → 0.690 |
| G10E | rewritten | 0.600 → 0.600 | 0.600 → 0.600 | 0.813 → 0.811 | 0.836 → 0.834 |
| G10N | fallback: negation_not_preserved | 0.600 → 0.600 | 0.500 → 0.500 | 0.865 → 0.865 | 0.747 → 0.747 |
| G11E | rewritten | 0.800 → 0.800 | 0.900 → 0.900 | 0.653 → 0.595 | 0.698 → 0.697 |
| G11N | rewritten | 1.000 → 0.700 | 0.700 → 0.800 | 0.764 → 0.416 | 0.698 → 0.546 |
| G12E | rewritten | 1.000 → 0.600 | 1.000 → 1.000 | 1.000 → 0.583 | 0.960 → 0.676 |
| G12N | rewritten | 0.000 → 0.400 | 0.100 → 0.200 | 0.192 → 0.448 | 0.266 → 0.471 |

### G01E

Original: graph neural network over-squashing bottleneck for long-range message passing

Used: mitigation of over-squashing bottlenecks in graph neural networks for long-range dependency modeling

Outcome: rewritten

### G01N

Original: Why does a model that repeatedly exchanges information between connected nodes struggle to use a signal originating many connections away, even when more processing layers are added?

Used: What are the theoretical limitations of message-passing neural networks regarding long-range dependency capture and the over-smoothing phenomenon as network depth increases?

Outcome: rewritten

### G02E

Original: attention sinks streaming transformer key value cache eviction

Used: attention sinks streaming transformer key value cache eviction

Outcome: fallback; timeout

### G02N

Original: I want a chatbot to process a conversation that never ends using fixed memory. Why does retaining a few words from the very beginning help when most older words are discarded?

Used: I want a chatbot to process a conversation that never ends using fixed memory. Why does retaining a few words from the very beginning help when most older words are discarded?

Outcome: fallback; negation_not_preserved

### G03E

Original: deep autoregressive cardinality estimation for correlated database columns and range predicates

Used: deep autoregressive models for cardinality estimation in databases with correlated columns and range predicates

Outcome: rewritten

### G03N

Original: My database badly misjudges how many rows will satisfy several filters together because the columns depend on one another. Can a model learn those relationships without needing labeled examples of every possible query?

Used: Can machine learning models estimate joint selectivity of correlated database columns without requiring labeled training data for every possible query combination?

Outcome: rewritten

### G04E

Original: conservative Q-learning offline reinforcement learning value overestimation out of distribution actions

Used: conservative Q-learning offline reinforcement learning value overestimation out of distribution actions

Outcome: fallback; invalid_or_unavailable_response

### G04N

Original: I have recordings of decisions made by an older controller, but cannot let a new controller experiment in the real environment. How can it avoid preferring actions that barely appear in the recordings just because their estimated rewards look unrealistically high?

Used: How can offline reinforcement learning agents mitigate overestimation bias for underrepresented actions in historical decision datasets when real-world environment interaction is prohibited?

Outcome: rewritten

### G05E

Original: rank one model editing localized factual associations transformer feedforward weights

Used: methods for ranking model editing techniques targeting localized factual associations within transformer feedforward network weights

Outcome: rewritten

### G05N

Original: A pretrained language model remembers one outdated fact. Can I directly change the small part of its internal computation responsible for that fact without retraining everything or damaging unrelated knowledge?

Used: Methods for targeted model editing to update specific factual knowledge in pretrained language models without full retraining or catastrophic forgetting of unrelated information.

Outcome: rewritten

### G06E

Original: adversary resilient learned Bloom filters adaptive false positive attacks

Used: Robustness of learned Bloom filters against adaptive false positive rate manipulation attacks

Outcome: rewritten

### G06N

Original: A service uses a tiny memory-efficient structure to answer whether an item belongs to a stored set. How can it remain trustworthy when an attacker adaptively chooses missing items specifically to trigger false alarms?

Used: How can memory-efficient probabilistic membership data structures maintain integrity and false-positive rate guarantees against adaptive adversarial queries designed to trigger false alarms?

Outcome: rewritten

### G07E

Original: deep leakage from gradients reconstruction of private training data

Used: reconstruction of private training data from gradients via deep leakage attacks

Outcome: rewritten

### G07N

Original: Several organizations train a shared neural network by exchanging parameter updates rather than raw examples. Could someone reconstruct private photographs or original text from those exchanged numbers?

Used: Can private training data, such as images or text, be reconstructed from parameter updates exchanged during collaborative neural network training?

Outcome: rewritten

### G08E

Original: score based diffusion accelerated MRI reconstruction data consistency projection

Used: accelerated MRI reconstruction using score-based diffusion models with data consistency projection layers

Outcome: rewritten

### G08N

Original: A hospital scanner collected only a fraction of the measurements normally needed for a clear image. Can a generative method repeatedly refine the reconstruction while forcing it to agree with the measurements that were actually collected?

Used: A hospital scanner collected only a fraction of the measurements normally needed for a clear image. Can a generative method repeatedly refine the reconstruction while forcing it to agree with the measurements that were actually collected?

Outcome: fallback; timeout

### G09E

Original: automated digitisation archaeological pottery drawings object detection classification

Used: automated digitization of archaeological pottery illustrations using object detection and classification methods

Outcome: rewritten

### G09N

Original: I have thousands of old archaeological publications containing hand-drawn outlines of ancient clay vessels. Is there a system that can automatically locate those drawings and convert them into structured searchable records?

Used: Automated detection and vectorization of hand-drawn archaeological vessel outlines from digitized historical publications for structured database indexing.

Outcome: rewritten

### G10E

Original: cosmic ray muon radiography hidden void Khufu pyramid

Used: application of cosmic ray muon radiography for the detection of hidden voids within the Khufu pyramid

Outcome: rewritten

### G10N

Original: Can scientists find previously unknown empty chambers deep inside the Great Pyramid by measuring naturally arriving particles from space, without drilling or opening its walls?

Used: Can scientists find previously unknown empty chambers deep inside the Great Pyramid by measuring naturally arriving particles from space, without drilling or opening its walls?

Outcome: fallback; negation_not_preserved

### G11E

Original: seismic monitoring telecom optical fiber network laser interferometry earthquake detection

Used: seismic event detection using laser interferometry on existing telecommunication optical fiber networks

Outcome: rewritten

### G11N

Original: Could an ordinary long-distance internet cable serve as an earthquake detector by measuring extremely small physical changes along it, while remaining compatible with normal data traffic?

Used: Feasibility of utilizing existing long-distance submarine fiber-optic telecommunication cables for seismic sensing via distributed acoustic sensing or phase-sensitive reflectometry without disrupting concurrent data transmission.

Outcome: rewritten

### G12E

Original: unsupervised label shift adaptation changing class priors deployment

Used: unsupervised domain adaptation methods for handling label shift and changing class priors during model deployment

Outcome: rewritten

### G12N

Original: A wildlife image classifier was trained on balanced animal categories, but after deployment it mostly sees just a few species. If the appearance of each species stays the same, can it adjust its predictions using only new unlabeled images?

Used: Can a wildlife image classifier, initially trained on a balanced dataset, adapt its predictions to a non-stationary class distribution using only unlabeled data during inference, assuming constant feature distributions for individual species?

Outcome: rewritten

## All metrics and cutoffs

`per_query_metrics.csv/json` and `aggregate_metrics.csv/json` include cutoffs 1, 5, 10, 20 and binary thresholds ≥1, ≥2, ≥3: precision, pooled recall, pooled F1, graded nDCG, reciprocal rank/MRR, success rate, pooled AP/MAP, normalized AP, and anchor hit/reciprocal rank. `successful_rewrites_only.csv` reports the conditional 19-query comparison alongside its matched originals; it must not replace the 24-query end-to-end result.

## Latency

| Scope | n | Median ms | p95 ms | Mean ms |
|---|---:|---:|---:|---:|
| rewrite_attempt | 24 | 1545.7 | 2986.7 | 1641.7 |
| successful_uncached_rewrite | 19 | 1569.8 | 2144.8 | 1622.4 |
| original_comparison | 24 | 2330.6 | 11792.3 | 4807.3 |
| additional_assisted_pipeline_success | 19 | 2984.2 | 4413.2 | 3181.0 |

Rewrite latency includes provider request or cache lookup/validation. Additional assisted-pipeline latency includes rewrite, extra query encoding, dense retrieval, fusion and metadata work; it is additional work after the original results are ready. The original comparison timing bundles the original three retrieval modes. These are component timings, not isolated HTTP timings or concurrent-load throughput. No additional requests were made to measure cached latency.

## Judgment coverage and comparability

Reused all 1,276 frozen prior query–paper AI labels, unchanged. Read and graded all 203 newly encountered full abstracts against their original query, with shuffled inputs that omitted retrieval modes/ranks/scores. Total expanded pool: 1,479 judged query–paper pairs. Relevance grades: 3 directly satisfies central need and constraints; 2 substantially useful with a secondary omission; 1 adjacent background; 0 wrong problem. New assessments are primary same-system AI judgments, without an independent human audit.

Fresh original-query lists exactly matched 72/72 corresponding historical top-20 lists. See `baseline_stability.csv`.

Pooled recall/AP use all judged relevant papers in the old pool plus newly retrieved papers; they are not full-corpus recall/AP. nDCG ideal gains also use this expanded common pool. Therefore compare methods inside this report; absolute pooled recall/AP or nDCG values may differ from the older report because the denominator/ideal pool grew. New unjudged papers were not silently treated as irrelevant. Existing assessed pools include historical SPECTER results, but no SPECTER retrieval was rerun in this Qwen reformulation experiment.

## Files

- `G01E.json` … `G12N.json`: exact original and enhancement responses, configurations, raw candidates and provenance.
- `manifest.json`: frozen source hashes and model/configuration metadata.
- `novel_judgments.jsonl`, `blind_novel/`, `novel_judgments_full_abstracts.md`: all new evidence and rationales.
- `retrieved_papers.jsonl` and `retrieved_papers_full_abstracts.md`: full metadata/abstracts and per-method ranks for all retrieved query–paper pairs.
- `results.jsonl`: top-20 ranks/raw scores for all five methods.
- Metric CSV/JSON files, paired comparisons, latency, baseline stability, validation.

## Limitations

This reuses an already inspected development set with only 12 independent topics; it is not a held-out benchmark. Rewriting occurred once per query under the production deadline, so generation variability and day-to-day provider reliability are not measured. AI relevance grades are provisional, particularly for adjacent methods and domain-transfer claims. No default-on recommendation should rely on aggregate scores alone: inspect per-query losses and semantic drift.

## Metrics at every primary cutoff (grade ≥2)

| Wording | Method | k | P@k | Pooled R@k | Pooled F1@k | nDCG@k | MRR@k | Success@k | Pooled MAP@k | Normalized MAP@k | Anchor hit@k |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| natural | bm25 | 1 | 0.333 | 0.012 | 0.023 | 0.238 | 0.333 | 0.333 | 0.012 | 0.333 | 0.083 |
| natural | bm25 | 5 | 0.167 | 0.048 | 0.069 | 0.182 | 0.419 | 0.583 | 0.027 | 0.124 | 0.167 |
| natural | bm25 | 10 | 0.167 | 0.096 | 0.109 | 0.177 | 0.419 | 0.583 | 0.043 | 0.097 | 0.167 |
| natural | bm25 | 20 | 0.133 | 0.143 | 0.125 | 0.192 | 0.425 | 0.667 | 0.055 | 0.071 | 0.250 |
| natural | qwen | 1 | 0.500 | 0.044 | 0.079 | 0.492 | 0.500 | 0.500 | 0.044 | 0.500 | 0.250 |
| natural | qwen | 5 | 0.383 | 0.158 | 0.207 | 0.394 | 0.521 | 0.583 | 0.151 | 0.361 | 0.250 |
| natural | qwen | 10 | 0.367 | 0.296 | 0.290 | 0.444 | 0.530 | 0.667 | 0.229 | 0.346 | 0.250 |
| natural | qwen | 20 | 0.312 | 0.489 | 0.334 | 0.525 | 0.550 | 0.917 | 0.308 | 0.342 | 0.500 |
| natural | hybrid_qwen | 1 | 0.417 | 0.026 | 0.047 | 0.468 | 0.417 | 0.417 | 0.026 | 0.417 | 0.250 |
| natural | hybrid_qwen | 5 | 0.383 | 0.152 | 0.201 | 0.403 | 0.544 | 0.750 | 0.117 | 0.287 | 0.250 |
| natural | hybrid_qwen | 10 | 0.317 | 0.216 | 0.232 | 0.412 | 0.553 | 0.833 | 0.152 | 0.247 | 0.417 |
| natural | hybrid_qwen | 20 | 0.250 | 0.354 | 0.260 | 0.433 | 0.557 | 0.917 | 0.195 | 0.221 | 0.417 |
| natural | reformulated_qwen | 1 | 0.750 | 0.054 | 0.098 | 0.599 | 0.750 | 0.750 | 0.054 | 0.750 | 0.083 |
| natural | reformulated_qwen | 5 | 0.750 | 0.253 | 0.352 | 0.613 | 0.819 | 0.917 | 0.224 | 0.694 | 0.083 |
| natural | reformulated_qwen | 10 | 0.650 | 0.444 | 0.474 | 0.653 | 0.829 | 1.000 | 0.348 | 0.621 | 0.250 |
| natural | reformulated_qwen | 20 | 0.571 | 0.749 | 0.579 | 0.743 | 0.829 | 1.000 | 0.529 | 0.613 | 0.333 |
| natural | reformulated_hybrid | 1 | 0.667 | 0.053 | 0.096 | 0.635 | 0.667 | 0.667 | 0.053 | 0.667 | 0.167 |
| natural | reformulated_hybrid | 5 | 0.567 | 0.204 | 0.276 | 0.549 | 0.792 | 0.917 | 0.170 | 0.473 | 0.250 |
| natural | reformulated_hybrid | 10 | 0.525 | 0.325 | 0.365 | 0.558 | 0.792 | 0.917 | 0.245 | 0.444 | 0.417 |
| natural | reformulated_hybrid | 20 | 0.433 | 0.523 | 0.429 | 0.593 | 0.796 | 1.000 | 0.344 | 0.409 | 0.417 |
| expert | bm25 | 1 | 1.000 | 0.054 | 0.100 | 0.905 | 1.000 | 1.000 | 0.054 | 1.000 | 0.500 |
| expert | bm25 | 5 | 0.883 | 0.231 | 0.331 | 0.797 | 1.000 | 1.000 | 0.210 | 0.841 | 0.750 |
| expert | bm25 | 10 | 0.775 | 0.351 | 0.427 | 0.765 | 1.000 | 1.000 | 0.314 | 0.754 | 0.833 |
| expert | bm25 | 20 | 0.675 | 0.534 | 0.532 | 0.766 | 1.000 | 1.000 | 0.461 | 0.707 | 0.917 |
| expert | qwen | 1 | 1.000 | 0.054 | 0.100 | 0.952 | 1.000 | 1.000 | 0.054 | 1.000 | 0.750 |
| expert | qwen | 5 | 0.867 | 0.217 | 0.314 | 0.798 | 1.000 | 1.000 | 0.209 | 0.850 | 0.750 |
| expert | qwen | 10 | 0.800 | 0.355 | 0.435 | 0.787 | 1.000 | 1.000 | 0.319 | 0.783 | 0.833 |
| expert | qwen | 20 | 0.708 | 0.567 | 0.560 | 0.800 | 1.000 | 1.000 | 0.481 | 0.743 | 0.833 |
| expert | hybrid_qwen | 1 | 1.000 | 0.054 | 0.100 | 0.952 | 1.000 | 1.000 | 0.054 | 1.000 | 0.667 |
| expert | hybrid_qwen | 5 | 0.933 | 0.229 | 0.333 | 0.829 | 1.000 | 1.000 | 0.217 | 0.916 | 0.750 |
| expert | hybrid_qwen | 10 | 0.858 | 0.401 | 0.481 | 0.838 | 1.000 | 1.000 | 0.364 | 0.865 | 0.917 |
| expert | hybrid_qwen | 20 | 0.742 | 0.589 | 0.586 | 0.848 | 1.000 | 1.000 | 0.521 | 0.801 | 1.000 |
| expert | reformulated_qwen | 1 | 1.000 | 0.054 | 0.100 | 0.952 | 1.000 | 1.000 | 0.054 | 1.000 | 0.667 |
| expert | reformulated_qwen | 5 | 0.800 | 0.200 | 0.289 | 0.756 | 1.000 | 1.000 | 0.182 | 0.760 | 0.750 |
| expert | reformulated_qwen | 10 | 0.767 | 0.339 | 0.417 | 0.748 | 1.000 | 1.000 | 0.289 | 0.721 | 0.833 |
| expert | reformulated_qwen | 20 | 0.671 | 0.557 | 0.539 | 0.775 | 1.000 | 1.000 | 0.440 | 0.671 | 0.833 |
| expert | reformulated_hybrid | 1 | 1.000 | 0.054 | 0.100 | 0.905 | 1.000 | 1.000 | 0.054 | 1.000 | 0.583 |
| expert | reformulated_hybrid | 5 | 0.917 | 0.219 | 0.321 | 0.801 | 1.000 | 1.000 | 0.203 | 0.894 | 0.750 |
| expert | reformulated_hybrid | 10 | 0.867 | 0.395 | 0.480 | 0.812 | 1.000 | 1.000 | 0.352 | 0.867 | 0.917 |
| expert | reformulated_hybrid | 20 | 0.729 | 0.586 | 0.581 | 0.828 | 1.000 | 1.000 | 0.510 | 0.781 | 0.917 |
| all | bm25 | 1 | 0.667 | 0.033 | 0.062 | 0.571 | 0.667 | 0.667 | 0.033 | 0.667 | 0.292 |
| all | bm25 | 5 | 0.525 | 0.140 | 0.200 | 0.489 | 0.710 | 0.792 | 0.119 | 0.483 | 0.458 |
| all | bm25 | 10 | 0.471 | 0.223 | 0.268 | 0.471 | 0.710 | 0.792 | 0.179 | 0.426 | 0.500 |
| all | bm25 | 20 | 0.404 | 0.338 | 0.329 | 0.479 | 0.713 | 0.833 | 0.258 | 0.389 | 0.583 |
| all | qwen | 1 | 0.750 | 0.049 | 0.090 | 0.722 | 0.750 | 0.750 | 0.049 | 0.750 | 0.500 |
| all | qwen | 5 | 0.625 | 0.188 | 0.261 | 0.596 | 0.760 | 0.792 | 0.180 | 0.606 | 0.500 |
| all | qwen | 10 | 0.583 | 0.325 | 0.363 | 0.616 | 0.765 | 0.833 | 0.274 | 0.565 | 0.542 |
| all | qwen | 20 | 0.510 | 0.528 | 0.447 | 0.663 | 0.775 | 0.958 | 0.394 | 0.543 | 0.667 |
| all | hybrid_qwen | 1 | 0.708 | 0.040 | 0.074 | 0.710 | 0.708 | 0.708 | 0.040 | 0.708 | 0.458 |
| all | hybrid_qwen | 5 | 0.658 | 0.191 | 0.267 | 0.616 | 0.772 | 0.875 | 0.167 | 0.602 | 0.500 |
| all | hybrid_qwen | 10 | 0.588 | 0.309 | 0.357 | 0.625 | 0.776 | 0.917 | 0.258 | 0.556 | 0.667 |
| all | hybrid_qwen | 20 | 0.496 | 0.471 | 0.423 | 0.640 | 0.779 | 0.958 | 0.358 | 0.511 | 0.708 |
| all | reformulated_qwen | 1 | 0.875 | 0.054 | 0.099 | 0.776 | 0.875 | 0.875 | 0.054 | 0.875 | 0.375 |
| all | reformulated_qwen | 5 | 0.775 | 0.226 | 0.320 | 0.685 | 0.910 | 0.958 | 0.203 | 0.727 | 0.417 |
| all | reformulated_qwen | 10 | 0.708 | 0.391 | 0.446 | 0.701 | 0.914 | 1.000 | 0.319 | 0.671 | 0.542 |
| all | reformulated_qwen | 20 | 0.621 | 0.653 | 0.559 | 0.759 | 0.914 | 1.000 | 0.485 | 0.642 | 0.583 |
| all | reformulated_hybrid | 1 | 0.833 | 0.054 | 0.098 | 0.770 | 0.833 | 0.833 | 0.054 | 0.833 | 0.375 |
| all | reformulated_hybrid | 5 | 0.742 | 0.211 | 0.298 | 0.675 | 0.896 | 0.958 | 0.186 | 0.683 | 0.500 |
| all | reformulated_hybrid | 10 | 0.696 | 0.360 | 0.422 | 0.685 | 0.896 | 0.958 | 0.299 | 0.655 | 0.667 |
| all | reformulated_hybrid | 20 | 0.581 | 0.555 | 0.505 | 0.710 | 0.898 | 1.000 | 0.427 | 0.595 | 0.667 |

## Relevance-threshold sensitivity

Graded nDCG is unchanged across binary thresholds; precision, recall, reciprocal rank and AP depend on the relevance threshold.

| Wording | Method | Relevant grade | P@10 | MRR@10 | Pooled R@20 | Pooled MAP@10 |
|---|---|---|---:|---:|---:|---:|
| natural | bm25 | ≥1 | 0.467 | 0.720 | 0.174 | 0.070 |
| natural | qwen | ≥1 | 0.917 | 1.000 | 0.445 | 0.242 |
| natural | hybrid_qwen | ≥1 | 0.800 | 1.000 | 0.343 | 0.179 |
| natural | reformulated_qwen | ≥1 | 0.983 | 0.958 | 0.469 | 0.257 |
| natural | reformulated_hybrid | ≥1 | 0.808 | 1.000 | 0.358 | 0.181 |
| natural | bm25 | ≥3 | 0.042 | 0.178 | 0.116 | 0.031 |
| natural | qwen | ≥3 | 0.125 | 0.361 | 0.412 | 0.178 |
| natural | hybrid_qwen | ≥3 | 0.192 | 0.469 | 0.338 | 0.154 |
| natural | reformulated_qwen | ≥3 | 0.342 | 0.572 | 0.687 | 0.267 |
| natural | reformulated_hybrid | ≥3 | 0.300 | 0.694 | 0.509 | 0.233 |
| expert | bm25 | ≥1 | 0.967 | 1.000 | 0.417 | 0.216 |
| expert | qwen | ≥1 | 1.000 | 1.000 | 0.434 | 0.225 |
| expert | hybrid_qwen | ≥1 | 1.000 | 1.000 | 0.443 | 0.225 |
| expert | reformulated_qwen | ≥1 | 0.983 | 1.000 | 0.443 | 0.221 |
| expert | reformulated_hybrid | ≥1 | 1.000 | 1.000 | 0.442 | 0.225 |
| expert | bm25 | ≥3 | 0.475 | 0.884 | 0.548 | 0.316 |
| expert | qwen | ≥3 | 0.508 | 0.917 | 0.537 | 0.301 |
| expert | hybrid_qwen | ≥3 | 0.567 | 0.925 | 0.656 | 0.344 |
| expert | reformulated_qwen | ≥3 | 0.475 | 0.917 | 0.545 | 0.268 |
| expert | reformulated_hybrid | ≥3 | 0.533 | 0.869 | 0.639 | 0.321 |
| all | bm25 | ≥1 | 0.717 | 0.860 | 0.295 | 0.143 |
| all | qwen | ≥1 | 0.958 | 1.000 | 0.439 | 0.233 |
| all | hybrid_qwen | ≥1 | 0.900 | 1.000 | 0.393 | 0.202 |
| all | reformulated_qwen | ≥1 | 0.983 | 0.979 | 0.456 | 0.239 |
| all | reformulated_hybrid | ≥1 | 0.904 | 1.000 | 0.400 | 0.203 |
| all | bm25 | ≥3 | 0.258 | 0.531 | 0.332 | 0.173 |
| all | qwen | ≥3 | 0.317 | 0.639 | 0.475 | 0.240 |
| all | hybrid_qwen | ≥3 | 0.379 | 0.697 | 0.497 | 0.249 |
| all | reformulated_qwen | ≥3 | 0.408 | 0.744 | 0.616 | 0.268 |
| all | reformulated_hybrid | ≥3 | 0.417 | 0.782 | 0.574 | 0.277 |
