# arXiv benchmark: newly assessed retrieval evaluation

**Provisional AI relevance judgments; not independent human ground truth.** All 1,276 exported query–paper pairs were read and graded against their own query, using shuffled pools without modes/ranks during grading. Prior evaluation grades were not reused. Retrieval and embeddings were not changed or rerun.

## Design and relevance rubric

24 queries represent 12 research problems, each with expert and natural-language wording. Five modes use the same indexed corpus and production defaults. Each list contains 20 results. Grades: 3 directly answers the specific need; 2 substantially useful; 1 adjacent/background; 0 irrelevant. Primary binary relevance is grade ≥2. Sensitivity thresholds ≥1 and ≥3 are also exported. Judgments use the complete supplied abstract; they cannot establish full-text claims. Assessors are AI agents from the same system, not independent human judges.

## Primary results

### Natural wording

| Mode | P@5 | P@10 | nDCG@10 | MRR@10 | Success@10 | pooled Recall@20 | pooled MAP@10 | Anchor hit@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bm25 | 0.167 | 0.167 | 0.233 | 0.419 | 0.583 | 0.266 | 0.067 | 0.167 |
| specter | 0.167 | 0.183 | 0.322 | 0.325 | 0.667 | 0.310 | 0.099 | 0.250 |
| qwen | 0.383 | 0.367 | 0.515 | 0.530 | 0.667 | 0.684 | 0.263 | 0.250 |
| hybrid_specter | 0.333 | 0.233 | 0.373 | 0.471 | 0.750 | 0.398 | 0.160 | 0.333 |
| hybrid_qwen | 0.383 | 0.317 | 0.507 | 0.553 | 0.833 | 0.516 | 0.201 | 0.417 |

### Expert wording

| Mode | P@5 | P@10 | nDCG@10 | MRR@10 | Success@10 | pooled Recall@20 | pooled MAP@10 | Anchor hit@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bm25 | 0.883 | 0.775 | 0.765 | 1.000 | 1.000 | 0.555 | 0.325 | 0.833 |
| specter | 0.817 | 0.650 | 0.744 | 0.958 | 1.000 | 0.424 | 0.270 | 0.583 |
| qwen | 0.867 | 0.800 | 0.787 | 1.000 | 1.000 | 0.589 | 0.331 | 0.833 |
| hybrid_specter | 0.900 | 0.817 | 0.832 | 1.000 | 1.000 | 0.574 | 0.356 | 0.667 |
| hybrid_qwen | 0.933 | 0.858 | 0.838 | 1.000 | 1.000 | 0.612 | 0.376 | 0.917 |

### All wording (E/N averaged within the 12 topics)

| Mode | P@5 | P@10 | nDCG@10 | MRR@10 | Success@10 | pooled Recall@20 | pooled MAP@10 | Anchor hit@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bm25 | 0.525 | 0.471 | 0.499 | 0.710 | 0.792 | 0.411 | 0.196 | 0.500 |
| specter | 0.492 | 0.417 | 0.533 | 0.642 | 0.833 | 0.367 | 0.185 | 0.417 |
| qwen | 0.625 | 0.583 | 0.651 | 0.765 | 0.833 | 0.637 | 0.297 | 0.542 |
| hybrid_specter | 0.617 | 0.525 | 0.603 | 0.735 | 0.875 | 0.486 | 0.258 | 0.500 |
| hybrid_qwen | 0.658 | 0.588 | 0.673 | 0.776 | 0.917 | 0.564 | 0.288 | 0.667 |

## Metrics at every cutoff (grade ≥2)

AP below uses the pooled map_cut denominator. All values are macro averages; MRR is average RR.

| Wording | Mode | k | P@k | pooled R@k | pooled F1@k | nDCG@k | MRR@k | Success@k | pooled MAP@k | Anchor hit@k |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| natural | bm25 | 1 | 0.333 | 0.017 | 0.032 | 0.238 | 0.333 | 0.333 | 0.017 | 0.083 |
| natural | bm25 | 5 | 0.167 | 0.075 | 0.097 | 0.217 | 0.419 | 0.583 | 0.042 | 0.167 |
| natural | bm25 | 10 | 0.167 | 0.144 | 0.143 | 0.233 | 0.419 | 0.583 | 0.067 | 0.167 |
| natural | bm25 | 20 | 0.133 | 0.266 | 0.161 | 0.273 | 0.425 | 0.667 | 0.093 | 0.250 |
| natural | specter | 1 | 0.250 | 0.022 | 0.040 | 0.278 | 0.250 | 0.250 | 0.022 | 0.083 |
| natural | specter | 5 | 0.167 | 0.072 | 0.094 | 0.265 | 0.278 | 0.333 | 0.058 | 0.167 |
| natural | specter | 10 | 0.183 | 0.231 | 0.157 | 0.322 | 0.325 | 0.667 | 0.099 | 0.250 |
| natural | specter | 20 | 0.138 | 0.310 | 0.158 | 0.346 | 0.331 | 0.750 | 0.122 | 0.250 |
| natural | qwen | 1 | 0.500 | 0.050 | 0.090 | 0.492 | 0.500 | 0.500 | 0.050 | 0.250 |
| natural | qwen | 5 | 0.383 | 0.179 | 0.229 | 0.433 | 0.521 | 0.583 | 0.169 | 0.250 |
| natural | qwen | 10 | 0.367 | 0.341 | 0.322 | 0.515 | 0.530 | 0.667 | 0.263 | 0.250 |
| natural | qwen | 20 | 0.312 | 0.684 | 0.374 | 0.637 | 0.550 | 0.917 | 0.367 | 0.500 |
| natural | hybrid_specter | 1 | 0.333 | 0.051 | 0.083 | 0.337 | 0.333 | 0.333 | 0.051 | 0.083 |
| natural | hybrid_specter | 5 | 0.333 | 0.242 | 0.219 | 0.359 | 0.471 | 0.750 | 0.132 | 0.333 |
| natural | hybrid_specter | 10 | 0.233 | 0.285 | 0.207 | 0.373 | 0.471 | 0.750 | 0.160 | 0.333 |
| natural | hybrid_specter | 20 | 0.183 | 0.398 | 0.214 | 0.402 | 0.475 | 0.833 | 0.196 | 0.333 |
| natural | hybrid_qwen | 1 | 0.417 | 0.046 | 0.080 | 0.468 | 0.417 | 0.417 | 0.046 | 0.250 |
| natural | hybrid_qwen | 5 | 0.383 | 0.197 | 0.242 | 0.457 | 0.544 | 0.750 | 0.149 | 0.250 |
| natural | hybrid_qwen | 10 | 0.317 | 0.348 | 0.275 | 0.507 | 0.553 | 0.833 | 0.201 | 0.417 |
| natural | hybrid_qwen | 20 | 0.250 | 0.516 | 0.294 | 0.551 | 0.557 | 0.917 | 0.255 | 0.417 |
| expert | bm25 | 1 | 1.000 | 0.056 | 0.103 | 0.905 | 1.000 | 1.000 | 0.056 | 0.500 |
| expert | bm25 | 5 | 0.883 | 0.237 | 0.340 | 0.797 | 1.000 | 1.000 | 0.216 | 0.750 |
| expert | bm25 | 10 | 0.775 | 0.362 | 0.441 | 0.765 | 1.000 | 1.000 | 0.325 | 0.833 |
| expert | bm25 | 20 | 0.675 | 0.555 | 0.550 | 0.766 | 1.000 | 1.000 | 0.481 | 0.917 |
| expert | specter | 1 | 0.917 | 0.053 | 0.098 | 0.929 | 0.917 | 0.917 | 0.053 | 0.583 |
| expert | specter | 5 | 0.817 | 0.207 | 0.302 | 0.811 | 0.958 | 1.000 | 0.198 | 0.583 |
| expert | specter | 10 | 0.650 | 0.302 | 0.367 | 0.744 | 0.958 | 1.000 | 0.270 | 0.583 |
| expert | specter | 20 | 0.542 | 0.424 | 0.430 | 0.710 | 0.958 | 1.000 | 0.366 | 0.667 |
| expert | qwen | 1 | 1.000 | 0.056 | 0.103 | 0.952 | 1.000 | 1.000 | 0.056 | 0.750 |
| expert | qwen | 5 | 0.867 | 0.223 | 0.324 | 0.798 | 1.000 | 1.000 | 0.215 | 0.750 |
| expert | qwen | 10 | 0.800 | 0.367 | 0.450 | 0.787 | 1.000 | 1.000 | 0.331 | 0.833 |
| expert | qwen | 20 | 0.708 | 0.589 | 0.578 | 0.800 | 1.000 | 1.000 | 0.502 | 0.833 |
| expert | hybrid_specter | 1 | 1.000 | 0.056 | 0.103 | 0.952 | 1.000 | 1.000 | 0.056 | 0.500 |
| expert | hybrid_specter | 5 | 0.900 | 0.239 | 0.344 | 0.837 | 1.000 | 1.000 | 0.227 | 0.667 |
| expert | hybrid_specter | 10 | 0.817 | 0.382 | 0.467 | 0.832 | 1.000 | 1.000 | 0.356 | 0.667 |
| expert | hybrid_specter | 20 | 0.704 | 0.574 | 0.574 | 0.827 | 1.000 | 1.000 | 0.517 | 0.917 |
| expert | hybrid_qwen | 1 | 1.000 | 0.056 | 0.103 | 0.952 | 1.000 | 1.000 | 0.056 | 0.667 |
| expert | hybrid_qwen | 5 | 0.933 | 0.236 | 0.344 | 0.829 | 1.000 | 1.000 | 0.224 | 0.750 |
| expert | hybrid_qwen | 10 | 0.858 | 0.413 | 0.497 | 0.838 | 1.000 | 1.000 | 0.376 | 0.917 |
| expert | hybrid_qwen | 20 | 0.742 | 0.612 | 0.605 | 0.848 | 1.000 | 1.000 | 0.543 | 1.000 |
| all | bm25 | 1 | 0.667 | 0.036 | 0.067 | 0.571 | 0.667 | 0.667 | 0.036 | 0.292 |
| all | bm25 | 5 | 0.525 | 0.156 | 0.218 | 0.507 | 0.710 | 0.792 | 0.129 | 0.458 |
| all | bm25 | 10 | 0.471 | 0.253 | 0.292 | 0.499 | 0.710 | 0.792 | 0.196 | 0.500 |
| all | bm25 | 20 | 0.404 | 0.411 | 0.356 | 0.520 | 0.713 | 0.833 | 0.287 | 0.583 |
| all | specter | 1 | 0.583 | 0.038 | 0.069 | 0.603 | 0.583 | 0.583 | 0.038 | 0.333 |
| all | specter | 5 | 0.492 | 0.140 | 0.198 | 0.538 | 0.618 | 0.667 | 0.128 | 0.375 |
| all | specter | 10 | 0.417 | 0.266 | 0.262 | 0.533 | 0.642 | 0.833 | 0.185 | 0.417 |
| all | specter | 20 | 0.340 | 0.367 | 0.294 | 0.528 | 0.645 | 0.875 | 0.244 | 0.458 |
| all | qwen | 1 | 0.750 | 0.053 | 0.096 | 0.722 | 0.750 | 0.750 | 0.053 | 0.500 |
| all | qwen | 5 | 0.625 | 0.201 | 0.276 | 0.616 | 0.760 | 0.792 | 0.192 | 0.500 |
| all | qwen | 10 | 0.583 | 0.354 | 0.386 | 0.651 | 0.765 | 0.833 | 0.297 | 0.542 |
| all | qwen | 20 | 0.510 | 0.637 | 0.476 | 0.719 | 0.775 | 0.958 | 0.435 | 0.667 |
| all | hybrid_specter | 1 | 0.667 | 0.053 | 0.093 | 0.645 | 0.667 | 0.667 | 0.053 | 0.292 |
| all | hybrid_specter | 5 | 0.617 | 0.241 | 0.281 | 0.598 | 0.735 | 0.875 | 0.180 | 0.500 |
| all | hybrid_specter | 10 | 0.525 | 0.333 | 0.337 | 0.603 | 0.735 | 0.875 | 0.258 | 0.500 |
| all | hybrid_specter | 20 | 0.444 | 0.486 | 0.394 | 0.615 | 0.738 | 0.917 | 0.357 | 0.625 |
| all | hybrid_qwen | 1 | 0.708 | 0.051 | 0.091 | 0.710 | 0.708 | 0.708 | 0.051 | 0.458 |
| all | hybrid_qwen | 5 | 0.658 | 0.217 | 0.293 | 0.643 | 0.772 | 0.875 | 0.187 | 0.500 |
| all | hybrid_qwen | 10 | 0.588 | 0.380 | 0.386 | 0.673 | 0.776 | 0.917 | 0.288 | 0.667 |
| all | hybrid_qwen | 20 | 0.496 | 0.564 | 0.450 | 0.699 | 0.779 | 0.958 | 0.399 | 0.708 |

## Per-query precision at 10

| Query | BM25 | SPECTER | Qwen | Hybrid SPECTER | Hybrid Qwen |
|---|---:|---:|---:|---:|---:|
| G01E | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| G01N | 0.00 | 0.10 | 0.00 | 0.10 | 0.00 |
| G02E | 0.70 | 0.20 | 0.70 | 0.60 | 1.00 |
| G02N | 0.00 | 0.00 | 0.10 | 0.00 | 0.00 |
| G03E | 1.00 | 0.80 | 0.80 | 1.00 | 0.90 |
| G03N | 0.00 | 0.00 | 0.00 | 0.00 | 0.10 |
| G04E | 1.00 | 0.90 | 1.00 | 1.00 | 1.00 |
| G04N | 0.30 | 0.10 | 0.00 | 0.20 | 0.10 |
| G05E | 0.80 | 0.60 | 1.00 | 0.80 | 0.80 |
| G05N | 0.50 | 0.20 | 0.40 | 0.70 | 0.40 |
| G06E | 0.40 | 0.30 | 0.40 | 0.60 | 0.50 |
| G06N | 0.00 | 0.10 | 0.50 | 0.00 | 0.10 |
| G07E | 1.00 | 0.80 | 0.80 | 0.90 | 0.90 |
| G07N | 0.30 | 0.00 | 0.40 | 0.20 | 0.70 |
| G08E | 1.00 | 0.80 | 1.00 | 1.00 | 1.00 |
| G08N | 0.20 | 0.60 | 0.90 | 0.30 | 0.70 |
| G09E | 0.60 | 0.40 | 0.50 | 0.40 | 0.70 |
| G09N | 0.30 | 0.20 | 0.50 | 0.40 | 0.40 |
| G10E | 0.50 | 0.60 | 0.60 | 0.60 | 0.60 |
| G10N | 0.10 | 0.00 | 0.60 | 0.10 | 0.50 |
| G11E | 0.70 | 0.60 | 0.80 | 1.00 | 0.90 |
| G11N | 0.30 | 0.80 | 1.00 | 0.70 | 0.70 |
| G12E | 0.60 | 0.80 | 1.00 | 0.90 | 1.00 |
| G12N | 0.00 | 0.10 | 0.00 | 0.10 | 0.10 |

### Exact query wording

- **G01E**: graph neural network over-squashing bottleneck for long-range message passing
- **G01N**: Why does a model that repeatedly exchanges information between connected nodes struggle to use a signal originating many connections away, even when more processing layers are added?
- **G02E**: attention sinks streaming transformer key value cache eviction
- **G02N**: I want a chatbot to process a conversation that never ends using fixed memory. Why does retaining a few words from the very beginning help when most older words are discarded?
- **G03E**: deep autoregressive cardinality estimation for correlated database columns and range predicates
- **G03N**: My database badly misjudges how many rows will satisfy several filters together because the columns depend on one another. Can a model learn those relationships without needing labeled examples of every possible query?
- **G04E**: conservative Q-learning offline reinforcement learning value overestimation out of distribution actions
- **G04N**: I have recordings of decisions made by an older controller, but cannot let a new controller experiment in the real environment. How can it avoid preferring actions that barely appear in the recordings just because their estimated rewards look unrealistically high?
- **G05E**: rank one model editing localized factual associations transformer feedforward weights
- **G05N**: A pretrained language model remembers one outdated fact. Can I directly change the small part of its internal computation responsible for that fact without retraining everything or damaging unrelated knowledge?
- **G06E**: adversary resilient learned Bloom filters adaptive false positive attacks
- **G06N**: A service uses a tiny memory-efficient structure to answer whether an item belongs to a stored set. How can it remain trustworthy when an attacker adaptively chooses missing items specifically to trigger false alarms?
- **G07E**: deep leakage from gradients reconstruction of private training data
- **G07N**: Several organizations train a shared neural network by exchanging parameter updates rather than raw examples. Could someone reconstruct private photographs or original text from those exchanged numbers?
- **G08E**: score based diffusion accelerated MRI reconstruction data consistency projection
- **G08N**: A hospital scanner collected only a fraction of the measurements normally needed for a clear image. Can a generative method repeatedly refine the reconstruction while forcing it to agree with the measurements that were actually collected?
- **G09E**: automated digitisation archaeological pottery drawings object detection classification
- **G09N**: I have thousands of old archaeological publications containing hand-drawn outlines of ancient clay vessels. Is there a system that can automatically locate those drawings and convert them into structured searchable records?
- **G10E**: cosmic ray muon radiography hidden void Khufu pyramid
- **G10N**: Can scientists find previously unknown empty chambers deep inside the Great Pyramid by measuring naturally arriving particles from space, without drilling or opening its walls?
- **G11E**: seismic monitoring telecom optical fiber network laser interferometry earthquake detection
- **G11N**: Could an ordinary long-distance internet cable serve as an earthquake detector by measuring extremely small physical changes along it, while remaining compatible with normal data traffic?
- **G12E**: unsupervised label shift adaptation changing class priors deployment
- **G12N**: A wildlife image classifier was trained on balanced animal categories, but after deployment it mostly sees just a few species. If the appearance of each species stays the same, can it adjust its predictions using only new unlabeled images?

## Paired uncertainty

Percentile 95% intervals from 10,000 paired topic bootstrap samples (seed 42). Combined-view resampling keeps expert/natural pairs together. Only 12 topics: intervals are descriptive, not a general proof of superiority; no multiplicity-adjusted significance claim. Full pairwise contrasts are in `paired_bootstrap.csv`.

| Wording | Comparison vs BM25 | Metric | Delta | 95% CI |
|---|---|---|---:|---|
| expert | specter | P@10 | -0.125 | [-0.225, -0.033] |
| expert | specter | nDCG@10 | -0.021 | [-0.101, +0.067] |
| expert | qwen | P@10 | +0.025 | [-0.058, +0.117] |
| expert | qwen | nDCG@10 | +0.022 | [-0.068, +0.128] |
| expert | hybrid_specter | P@10 | +0.042 | [-0.042, +0.125] |
| expert | hybrid_specter | nDCG@10 | +0.067 | [+0.004, +0.132] |
| expert | hybrid_qwen | P@10 | +0.083 | [+0.008, +0.175] |
| expert | hybrid_qwen | nDCG@10 | +0.073 | [+0.022, +0.143] |
| natural | specter | P@10 | +0.017 | [-0.108, +0.158] |
| natural | specter | nDCG@10 | +0.089 | [-0.047, +0.227] |
| natural | qwen | P@10 | +0.200 | [+0.025, +0.375] |
| natural | qwen | nDCG@10 | +0.283 | [+0.116, +0.448] |
| natural | hybrid_specter | P@10 | +0.067 | [+0.000, +0.142] |
| natural | hybrid_specter | nDCG@10 | +0.141 | [+0.028, +0.261] |
| natural | hybrid_qwen | P@10 | +0.150 | [+0.033, +0.275] |
| natural | hybrid_qwen | nDCG@10 | +0.275 | [+0.178, +0.372] |
| all | specter | P@10 | -0.054 | [-0.142, +0.033] |
| all | specter | nDCG@10 | +0.034 | [-0.052, +0.118] |
| all | qwen | P@10 | +0.112 | [+0.013, +0.212] |
| all | qwen | nDCG@10 | +0.152 | [+0.069, +0.228] |
| all | hybrid_specter | P@10 | +0.054 | [-0.008, +0.125] |
| all | hybrid_specter | nDCG@10 | +0.104 | [+0.035, +0.177] |
| all | hybrid_qwen | P@10 | +0.117 | [+0.042, +0.188] |
| all | hybrid_qwen | nDCG@10 | +0.174 | [+0.122, +0.224] |

## Threshold sensitivity

| Wording | Mode | P@10 (≥1) | P@10 (≥2) | P@10 (≥3) |
|---|---|---:|---:|---:|
| natural | bm25 | 0.467 | 0.167 | 0.042 |
| natural | specter | 0.558 | 0.183 | 0.100 |
| natural | qwen | 0.917 | 0.367 | 0.125 |
| natural | hybrid_specter | 0.533 | 0.233 | 0.133 |
| natural | hybrid_qwen | 0.800 | 0.317 | 0.192 |
| expert | bm25 | 0.967 | 0.775 | 0.475 |
| expert | specter | 0.900 | 0.650 | 0.500 |
| expert | qwen | 1.000 | 0.800 | 0.508 |
| expert | hybrid_specter | 0.975 | 0.817 | 0.583 |
| expert | hybrid_qwen | 1.000 | 0.858 | 0.567 |

## Latency

Cached original export measurements; three repeats per query, 72 observations per mode. Internal timings exclude shared metadata/status and HTTP overhead. Dense includes query encoding and vector lookup. Hybrid includes BM25+dense+fusion. These are not isolated standalone HTTP mode measurements. Full bundled HTTP timings remain in the original export report.

| Mode | Timing scope | Median ms | P95 ms |
|---|---|---:|---:|
| bm25 | bm25_ms | 204.0 | 535.7 |
| specter | dense_total_ms | 836.0 | 1544.8 |
| qwen | dense_total_ms | 1826.8 | 2724.3 |
| hybrid_specter | hybrid_pipeline_ms | 966.7 | 1659.4 |
| hybrid_qwen | hybrid_pipeline_ms | 2125.9 | 2916.4 |

## Definitions and limits

Metrics are macro-averaged over queries; expert and natural subsets each contain 12 topics. Cutoffs 1,5,10,20 and thresholds 1,2,3 are available in the JSON/CSV files. MRR is the average of per-query RR, MAP the average of per-query AP.

- Precision@k = number of grade≥threshold results in top k / k.
- Pooled Recall@k = that number / relevant documents in this query’s union of five top20 lists. Pooled F1 uses that precision and pooled recall. These are not corpus recall or corpus F1.
- Pooled AP@k = sum of precision at each relevant rank ≤k divided by all relevant papers in the pool (the map_cut convention). AP_normalized@k additionally uses min(k, relevant pool size) as denominator. Neither is untruncated corpus MAP.
- nDCG@k uses gain 2^grade−1 and log2(rank+1) discount, normalized against the ideal ordering of this query’s full judged pool. Binary threshold sensitivity does not change graded nDCG.
- RR@k = reciprocal rank of first relevant hit within cutoff, or zero. Success@k = any relevant hit.
- Anchor hit/RR are known-item diagnostics calculated separately from relevance; all 12 anchors are indexed. An anchor miss does not imply all retrieved papers are irrelevant.
- Empty relevant pools yield binary metrics zero and are counted in aggregate files. An all-zero graded pool yields nDCG zero.
- Judgment coverage is 100% of exported pools and returned top20. No unjudged document is silently labeled irrelevant.

True corpus recall, full-ranking MAP, R-precision beyond rank20, calibrated classification accuracy/AUC, and ANN recall against exact vector search cannot be established from these top20 exports. Their absence is a data limitation, not a zero score. No reranker or three-way fusion exists in this export.

The benchmark intentionally contains niche problems and expert terminology; it is a small, curated workload, not a representative sample of all users. Anchor-informed query construction and pooled candidate selection can bias results. AI grading and query wording differences remain sources of uncertainty. Human auditing of the saved rationale/grades is recommended before consequential model-selection decisions.

## Files and reproducibility

- `judgments.jsonl`: all grades, blind labels, arXiv IDs, confidence and per-paper evidence rationale.
- `per_query_metrics.csv` / `.json`: every query/mode/threshold metric at every cutoff.
- `aggregate_metrics.csv` / `.json`: expert, natural, overall macro averages.
- `paired_bootstrap.csv`: pairwise topic-cluster confidence intervals.
- `ranking_overlap.csv`: top10 overlap and Jaccard for all method pairs. `wording_robustness.csv`: natural-minus-expert paired differences.
- `latency_summary.csv`, `validation.json`, `rubric.md`, `compute_metrics.py`.
- Original full abstracts and exact rankings remain unchanged in `../arxiv_benchmark_2026/`.
## Interpretation and spot audit

On natural wording, the highest observed mean nDCG@10 belongs to **qwen (0.515)**. Qwen dense P@10 is 0.367, BM25 0.167, SPECTER 0.183, and BM25+Qwen 0.317. These describe this curated sample and these AI judgments; consult paired intervals before treating small differences as established.

On expert wording, the highest observed mean nDCG@10 belongs to **hybrid_qwen (0.838)**. Qwen dense P@10 is 0.800, BM25 0.775, SPECTER 0.650, and BM25+Qwen 0.858. These describe this curated sample and these AI judgments; consult paired intervals before treating small differences as established.

The 24-paper fixed spot audit initially agreed exactly on 20/24 grades (83.3%) and on binary relevance in 22/24 (91.7%). Four one-grade disagreements were re-read and the primary labels retained, with decisions saved in `audit_results.json`. This is a small same-system AI consistency check, not a human agreement estimate. `audit_sensitivity.csv` also recalculates primary scores using the initial alternative audit grades, so the consequences of retaining those labels remain visible.

The main boundary decisions were whether containment-based cardinality estimation met the unsupervised dependent-column requirement, whether general dependency learning was adjacent background, whether pyramid architecture alone helped muon imaging, and whether avalanche sensing demonstrated earthquake monitoring.

Assessment completion and source hashes are in `assessment_manifest.json` / `source_hashes.json`. Per-paper rationales and every full abstract are in `judged_papers_full_abstracts.md`. `large_wording_grade_differences.json` records shared E/N papers whose grades differ by more than one; wording can change relevance and this diagnostic never automatically overwrites grades.

Reproduce: run `compute_metrics.py`, `verify_metrics.py`, then `finalize_analysis.py` with the project virtualenv Python. Primary grade files and the original export are the inputs.
