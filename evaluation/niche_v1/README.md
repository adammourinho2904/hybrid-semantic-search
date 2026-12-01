# Niche research retrieval benchmark v1

Created a frozen, author-designed diagnostic benchmark of **12 research needs × 3 formulations = 36 queries**. It compares the existing BM25S, SPECTER2/Qdrant and RRF paths. Retrieval and ranking code are unchanged. The current API has neither recency ranking nor a cross-encoder; those are not simulated.

The goal is to test whether each method finds papers addressing a specific research need when its wording changes. A narrower scope does not guarantee fewer relevant papers, and dense search is not assumed to win. Topic frequencies have not been measured.

## Research needs and query formulations

Each topic has a technical query, a descriptive paraphrase and a concrete scenario. These target the same shared research need; interpretation is fixed by the required facets in topics.json. Application examples in scenarios illustrate the need rather than restricting relevance to that example dataset. Each source below was checked against the local canonical corpus; it anchors the existence of the research need, not an exhaustive list of relevant papers.

### N01: Certified removal from linear models (development)

- **technical:** certified machine unlearning for linear models
- **description:** removing selected training records from a linear predictor with a guarantee comparable to retraining without them
- **scenario:** A linear model has learned from records that must be deleted. How can their influence be removed with a formal guarantee relative to training without those records?

**Required:** Removal of selected training data from an already trained linear model; Formal certification or a statistical guarantee relative to retraining.

**Nearby misses:** Catastrophic forgetting while learning new tasks; Output suppression without removal guarantees; Unlearning only in nonlinear models without applicability to linear models.

**Research source:** [Certifiable Machine Unlearning for Linear Models](https://arxiv.org/abs/2106.15093).

### N02: Denoising from single noisy observations (test)

- **technical:** self-supervised blind-spot image denoising without clean targets or paired noisy observations
- **description:** learning to clean images when each scene has only one noisy observation and no clean reference
- **scenario:** I have one noisy microscope image per scene, no clean examples and no repeated captures. Which learning methods can remove the noise using those images alone?

**Required:** Image denoising learned without clean training targets; No requirement for two independent noisy captures of the same scene.

**Nearby misses:** Noise2Noise methods requiring paired captures; Supervised denoisers requiring clean targets; Image generation rather than denoising existing observations.

**Research source:** [Noise2Void - Learning Denoising from Single Noisy Images](https://arxiv.org/abs/1811.10980).

### N03: Reconstructing private inputs from gradients (test)

- **technical:** gradient inversion attacks reconstructing private training inputs from shared gradients
- **description:** recovering the original private training examples from the parameter updates a learner shares
- **scenario:** A participant shares gradients but hides its training examples. Can an attacker reconstruct the examples from those gradients?

**Required:** Adversary observes shared gradients or closely related model updates; Reconstructs training input content.

**Nearby misses:** Membership inference without reconstruction; Gradient compression for communication efficiency; Privacy defenses without analysis of reconstruction threats.

**Research source:** [Deep Leakage from Gradients](https://arxiv.org/abs/1906.08935).

### N04: Combining fine-tuning directions in weight space (development)

- **technical:** task arithmetic merging fine-tuned models using weight differences from a shared pretrained initialization
- **description:** combining skills by adding changes in model weights learned from the same starting model
- **scenario:** Several models were fine-tuned from the same starting weights. Can I combine their skills by manipulating their weight changes rather than training a new model?

**Required:** Fine-tuned models share a pretrained origin; Weight-space arithmetic or merging transfers or combines task behavior.

**Nearby misses:** Ensembling predictions only; Combining datasets followed by retraining; Retrieval of external tools rather than modification of weights.

**Research source:** [Editing Models with Task Arithmetic](https://arxiv.org/abs/2212.04089).

### N05: Transport-based adaptation without target labels (test)

- **technical:** optimal transport unsupervised domain adaptation aligning labeled source and unlabeled target distributions
- **description:** moving a labeled source distribution toward an unlabeled target distribution through a minimum-cost matching plan
- **scenario:** I have labels in one domain and only unlabeled data in another. Can a minimum-cost transport plan align them so a classifier transfers?

**Required:** Labeled source and unlabeled target domain adaptation; Optimal transport or transportation-plan alignment is central.

**Nearby misses:** Transport for image generation only; Supervised target adaptation requiring target labels; Generic domain adaptation without transportation-based alignment.

**Research source:** [Optimal Transport for Domain Adaptation](https://arxiv.org/abs/1507.00504).

### N06: Prediction coverage under covariate shift (test)

- **technical:** importance-weighted conformal prediction under covariate shift with invariant conditional response
- **description:** prediction intervals with coverage guarantees when input frequencies change but the relationship between inputs and outcomes stays the same
- **scenario:** Deployment inputs occur at different frequencies from calibration inputs, while the outcome given an input follows the same law. How can prediction intervals account for this shift and retain coverage guarantees?

**Required:** Prediction sets or intervals with conformal-style coverage guarantees; Covariate shift handled by weighting or equivalent adjustment.

**Nearby misses:** Calibration only under exchangeable data with no shift treatment; Arbitrary concept drift treated as equivalent to covariate shift; Point prediction accuracy without interval coverage.

**Research source:** [Conformal Prediction Under Covariate Shift](https://arxiv.org/abs/1904.06019).

### N07: Adapting with unlabeled test data alone (test)

- **technical:** fully test-time adaptation using entropy minimization without source data or target labels
- **description:** updating a deployed model using only incoming unlabeled test examples and its existing parameters
- **scenario:** My deployed classifier sees corrupted inputs. I have its weights and incoming unlabeled examples, but cannot access the training data. How can it adapt by reducing uncertainty in its predictions?

**Required:** Adaptation at inference using unlabeled target/test data and existing model; Prediction entropy or confidence objective; no required source training data.

**Nearby misses:** Source-dependent retraining; Supervised adaptation requiring deployment labels; Measuring uncertainty without model adaptation.

**Research source:** [Tent: Fully Test-time Adaptation by Entropy Minimization](https://arxiv.org/abs/2006.10726).

### N08: Long-range message bottlenecks in graphs (test)

- **technical:** graph neural network over-squashing long-range messages compressed into fixed-size representations
- **description:** graph models losing distant information because too many messages must pass through a small bottleneck
- **scenario:** A node prediction depends on far-away nodes, but their messages must pass through a narrow part of the graph into fixed-size vectors. What explains or alleviates this loss of information?

**Required:** Long-range information propagation in graph neural networks; Compression or structural bottleneck of many messages into limited representations.

**Nearby misses:** Over-smoothing alone without a message bottleneck connection; Generic graph classification benchmarks; Communication bottlenecks in distributed hardware.

**Research source:** [On the Bottleneck of Graph Neural Networks and its Practical   Implications](https://arxiv.org/abs/2006.05205).

### N09: Laser-noise cancellation with delayed links (development)

- **technical:** LISA time-delay interferometry cancellation of laser frequency noise with delayed link combinations
- **description:** canceling laser fluctuations by combining time-shifted measurements between spacecraft in a gravitational-wave detector
- **scenario:** Laser fluctuations overwhelm a space-based gravitational-wave signal. How can measurements between spacecraft be combined with appropriate time shifts to cancel that noise?

**Required:** Space-based laser interferometric gravitational-wave detection; Delayed combinations of inter-spacecraft measurements suppress laser frequency noise.

**Nearby misses:** Ground-based detector denoising only; Stabilizing an individual laser without delayed-link combination; Gravitational-wave source inference without instrument noise cancellation.

**Research source:** [Bayesian Time Delay Interferometry](https://arxiv.org/abs/2107.08174).

### N10: Lensing of unresolved stars in Andromeda (test)

- **technical:** pixel lensing of unresolved stars in M31 to constrain compact halo dark matter
- **description:** looking for temporary brightening of unresolved stars in Andromeda to test whether its halo contains compact dark objects
- **scenario:** Individual stars in Andromeda cannot be resolved. Can changes in the total light of small image regions reveal gravitational magnification events and constrain compact objects in the halo?

**Required:** Unresolved stellar populations in M31/Andromeda studied through pixel microlensing; Compact halo objects or dark-matter constraints are a target.

**Nearby misses:** Resolved Galactic stellar microlensing without the M31 connection; Strong lensing of distant galaxies; Ordinary variable stars without lensing interpretation.

**Research source:** [Pixel lensing towards M31 in principle and in practice](https://arxiv.org/abs/astro-ph/0004254).

### N11: Nonthermal revivals from special eigenstates (test)

- **technical:** quantum many-body scars nonthermal revivals in constrained Rydberg atom chains
- **description:** persistent oscillations in an interacting atom chain caused by a small set of unusual states inside an otherwise thermalizing spectrum
- **scenario:** A constrained chain of excited atoms repeatedly returns near its initial pattern instead of rapidly thermalizing. Can special eigenstates embedded in its spectrum explain these revivals?

**Required:** Many-body quantum scars or corresponding special embedded nonthermal eigenstates; Revivals or persistent dynamics in constrained interacting atom/spin chains.

**Nearby misses:** Single-particle quantum scars only; Many-body localization explained solely by disorder; Generic thermalization without the special-state mechanism.

**Research source:** [Quantum many-body scars](https://arxiv.org/abs/1711.03528).

### N12: Topologically protected soft mechanical edges (development)

- **technical:** topological floppy boundary modes in isostatic spring lattices
- **description:** spring networks whose edges can move easily because of their bulk topology while constraints balance degrees of freedom
- **scenario:** In a spring lattice with just enough constraints to balance motion, can bulk topology produce soft edge motions that survive local perturbations?

**Required:** Mechanical spring or frame lattices near isostatic/Maxwell constraint balance; Topology accounts for localized floppy or zero-frequency boundary modes.

**Nearby misses:** Electronic topological insulators without mechanical analogues; Generic acoustic band gaps without soft boundary modes; Mechanical flexibility without a topological explanation.

**Research source:** [Topological Boundary Modes in Isostatic Lattices](https://arxiv.org/abs/1308.0554).

## Frozen protocol

1. Select topics, query formulations, inclusion facets and nearby misses before running retrieval. The frozen snapshot and its SHA-256 are saved with the run. No topics are dropped because they favor a particular method. These are researcher-authored queries based on seed papers, not a representative sample of real user traffic.

2. Use identical API defaults for all queries: 100 candidates per branch, equal-weight RRF with k=60, HNSW ef=128 and top 10 displayed. Each request uses the existing POST /api/search comparison path. Intent is stored for traceability; the API encodes/tokenizes only query text. No query expansion, new ranking rule or alternate encoder is added. Each API call saves its run through the existing API behavior.

3. For each topic, pool the union of the top 10 from all three methods across all three formulations, deduplicate by arXiv ID, and add the independently selected anchor. Sharing a topic pool makes the ideal ranking and judgments consistent across its paraphrases. Papers are shuffled with a deterministic topic-specific seed. Full abstracts and paper links are shown without result scores, ranks or method provenance. Do not open raw runs while judging. Seed-paper titles are visible in this protocol, so judges should receive the judging folder alone where practical.

4. Read the rubric and judge each topic-paper pair once in judgments.csv. Grades: **3** directly addresses all required facets; **2** substantively addresses the need with a minor limitation; **1** background or misses a required facet; **0** unrelated. A general topical match is insufficient. Record a reason and assessor; use evidence_url for full-paper evidence when needed. Blank means unjudged, never irrelevant. No seed receives an automatic positive label. If the abstract is ambiguous, inspect the paper or leave the grade blank.

5. Score only once the whole pool has labels. Primary endpoint: **nDCG@10 separately for technical, description and scenario queries on test topics**. Secondary: P@5/10, MRR@5/10, and known-anchor hit@5/10. Compare dense and RRF with BM25 using paired topic deltas and topic bootstrap intervals. Also report each method’s change from technical wording to description/scenario wording. Do not treat the 36 paraphrases as independent topics.

6. Use four development topics (N01, N04, N09, N12) for tuning, keeping the other eight untouched until the configuration is fixed. This split is public and author-designed, not a hidden external test. Report all-topic results descriptively too. If test outcomes guide tuning, this set becomes development data; construct a new test set. Retain old broad-topic/exact-title evaluations as separate use cases rather than deleting difficult results.

7. Ideally obtain an independent second assessment, at least for all disagreements and a sample spanning every topic. Report assessor provenance and agreement before adjudication. If an assistant supplies labels, report them as provisional automated judgments. Do not claim human validation from these files.

## Interpreting the metrics

- nDCG uses graded gains 2^grade−1. Binary relevance for precision and MRR is grade ≥ 2. Precision divides by the requested k even when fewer results are returned. MRR is averaged over queries; it is undefined when the judged pool contains no positive paper.
- Pooled recall uses relevant papers discovered in this finite pool. It is not corpus recall. nDCG’s ideal also depends on the pool; a newly discovered relevant paper can change it. The selected anchor is not a complete gold standard.
- Pooling only top 10 is sufficient to judge these saved top-10 runs, but does not support Recall@100 claims. Pool new results before evaluating another system or configuration.
- Twelve topics make this a diagnostic pilot, not conclusive evidence of general superiority. Seed-informed query construction, small domain samples, relevance subjectivity and repeated query formulations remain limitations.
- Latencies are one observation per query with shared branches inside an API call. Cache and order affect them. They are descriptive component timings, not a production latency benchmark.

## Optional ANN diagnosis

To distinguish nearest-neighbor approximation from encoder quality, collect a separate run with --exact. This calls the existing API exact=True option and adds its top results to the judging pool. The scorer then reports ANN/exact top-10 overlap and dense nDCG for each. Exact cosine search removes ANN approximation; it does not make embeddings a relevance oracle. The exact sweep can be slow on this laptop. It was not run as part of the default collection.

## Commands

Run from the project root with the existing API ready at http://127.0.0.1:8000.

```bash
.venv/bin/python scripts/evaluate_niche.py collect
# Fill reports/niche_v1/judgments.csv using reports/niche_v1/judging/
.venv/bin/python scripts/evaluate_niche.py score
```

Collection resumes saved requests and preserves an existing judgments.csv. Changed topic files, retrieval source hashes or diagnostic settings require a new output directory. To run a separate exact diagnostic:

```bash
.venv/bin/python scripts/evaluate_niche.py collect --exact --output reports/niche_v1_exact
# Judge this larger pool before scoring it.
.venv/bin/python scripts/evaluate_niche.py score --output reports/niche_v1_exact
```

## Collected artifacts

- topics.json: editable definition for a future version; topics.frozen.json is authoritative for this run.
- reports/niche_v1/runs/: 36 existing API responses, including ordered results, raw scores, metadata, configuration, model provenance and component latencies. Keep these away from judges.
- reports/niche_v1/judging/: 12 method-blinded Markdown packets with full abstracts.
- reports/niche_v1/judgments.csv: blank relevance worksheet; no automatic grades.
- reports/niche_v1/pool.json: per-topic paper membership.
- reports/niche_v1/manifest.json: corpus/index status, settings, source hashes and pool sizes.
- After scoring: metrics.json with per-query values, split/formulation aggregates, paired differences, bootstrap intervals, wording effects and optional ANN diagnostics; report.md with metric tables.

Initial collection finished with **36 queries and 696 topic-paper pairs awaiting assessment**. All 12 anchors are present in the local corpus. Both indexes cover 3,215,242 canonical papers; Qdrant reported green. Quality scores have deliberately not been assigned.

| Topic | Pooled papers |
|---|---|
| N01 | 57 |
| N02 | 58 |
| N03 | 58 |
| N04 | 64 |
| N05 | 62 |
| N06 | 62 |
| N07 | 65 |
| N08 | 53 |
| N09 | 46 |
| N10 | 61 |
| N11 | 56 |
| N12 | 54 |
