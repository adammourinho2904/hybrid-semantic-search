# Problem-description retrieval benchmark v2

**36 queries describing 12 narrow research needs without naming their research methods.** Each topic has a brief need, a descriptive question and a scenario. This replaces the terminology-heavy query set for the current stress test. Version 1 and its results remain separate.

Queries avoid method names, paper titles, acronyms and distinctive specialist labels. Ordinary words such as pictures, atoms, springs and Andromeda are retained to communicate the need. Zero word overlap is not required: deliberately eliminating every shared word would make the questions unnatural. All 36 query texts were checked against a list of 29 specialist phrases, in addition to manual editing.

Topic titles and rubrics below contain technical language for assessors. **Only the query text is tokenized or encoded by the engine.** The API records the rubric as intent but does not use it for retrieval. The existing BM25S, SPECTER2/Qdrant and RRF paths and their defaults are unchanged.

## All query texts

### N01: Certified removal from linear models

- **brief:** Undo the effect of selected examples on a predictor that adds up weighted inputs, with proof that the result matches leaving those examples out.
- **description:** How can a predictor built by multiplying inputs by learned numbers and adding them up remove what it learned from selected records, with a guarantee comparable to learning again without those records?
- **scenario:** A predictor adds up measurements after multiplying each by a learned number. Some people ask for their records to be deleted. Can I remove their influence and prove the result is close to building the predictor without them?

### N02: Denoising from single noisy observations

- **brief:** Learn to clean up grainy pictures using just one imperfect picture of each scene and no clear examples.
- **description:** How can a program learn to remove random speckles from pictures when there are no clean examples and no repeated photographs of the same scene?
- **scenario:** I have one grainy picture of each sample. I cannot take another picture or supply a clear version. Can a program learn to recover the underlying image from this collection alone?

### N03: Reconstructing private inputs from gradients

- **brief:** Rebuild private examples from the numerical corrections shared while a prediction program learns.
- **description:** Can someone work out the original training pictures or text by observing the numerical changes a learner sends, even when the examples themselves stay hidden?
- **scenario:** A hospital keeps its records private but shares the numerical corrections computed while teaching a prediction program. Could someone use those corrections to recreate the records?

### N04: Combining fine-tuning directions in weight space

- **brief:** Combine abilities by adding the weight changes of programs taught from the same starting point.
- **description:** If several copies of one prediction program learn different skills, can I combine their changes to the internal numbers to obtain those skills without another training run?
- **scenario:** I copied the same starting program and taught each copy a different job. Can I add or subtract their changes from the starting numbers to combine abilities in one copy, without teaching it again?

### N05: Transport-based adaptation without target labels

- **brief:** Transfer a predictor to unlabeled examples by finding the cheapest way to move the labeled example cloud onto them.
- **description:** Can a predictor trained on examples with answers work on a different collection without answers by assigning a cost to moving examples between the two collections and minimizing the total?
- **scenario:** I know the answers for one collection but not another. Can I match the collections by treating their examples as piles to be moved at minimum total cost, then transfer the predictor?

### N06: Prediction coverage under covariate shift

- **brief:** Keep the promised success rate of prediction ranges when familiar kinds of inputs arrive in different proportions.
- **description:** How can ranges around predictions still contain the answer at the promised rate when input types become more or less common, but the relationship between each input and its answer stays unchanged?
- **scenario:** A system gives ranges intended to contain the answer nine times out of ten. At deployment, some kinds of cases are more common than before, but the answer for a given kind follows the same rule. How can the ranges account for this?

### N07: Adapting with unlabeled test data alone

- **brief:** Adjust a deployed classifier using only new examples without answers by making its predictions less uncertain.
- **description:** Can an existing picture classifier improve on unfamiliar-looking inputs by adjusting its internal numbers to make its answers more decisive, without old training examples or answers for the new pictures?
- **scenario:** My picture classifier performs badly on blurry pictures. I have its saved numbers and the incoming pictures, but no correct answers or original training set. Could making its predictions more decisive help it adjust?

### N08: Long-range message bottlenecks in graphs

- **brief:** Explain why distant clues disappear when too many messages in a network must pass through a narrow connection.
- **description:** Why can a predictor on connected objects miss distant clues when the clues must squeeze through a few links into a small fixed amount of memory?
- **scenario:** To predict something at one point in a network, I need information from many far-away points. Their messages all funnel through a narrow connection and get packed into a short list of numbers. How can this information loss be understood or reduced?

### N09: Laser-noise cancellation with delayed links

- **brief:** Cancel fluctuations in light sources by combining delayed measurements between spacecraft listening for ripples in space.
- **description:** How can readings of light exchanged between spacecraft be shifted in time and combined so fluctuations in the light sources disappear while a tiny stretching of space remains detectable?
- **scenario:** Several spacecraft exchange light beams to detect tiny changes in their separation caused by passing ripples in space. Fluctuations in the light sources swamp the signal. Can combining earlier and later readings cancel those fluctuations?

### N10: Lensing of unresolved stars in Andromeda

- **brief:** Use brief brightening of unresolved stars in Andromeda to look for invisible compact objects around the galaxy.
- **description:** Can short-lived increases in the combined light of stars too crowded to separate in Andromeda reveal invisible compact objects passing in front of them?
- **scenario:** I cannot separate individual stars in Andromeda in my pictures. Could temporary brightening of small picture regions reveal unseen objects bending the starlight and tell us how much of the galaxy's surrounding unseen mass consists of compact objects?

### N11: Nonthermal revivals from special eigenstates

- **brief:** Explain repeated returns of an interacting atom chain through a few unusual states inside its otherwise relaxing spectrum.
- **description:** Why does a chain of interacting excited atoms repeatedly return close to its starting pattern, and can a small set of unusual allowed states explain this?
- **scenario:** In a chain of excited atoms where neighboring excitations are restricted, the initial pattern keeps reappearing instead of quickly settling down. Can a few unusual states among otherwise ordinary ones explain these repeated returns?

### N12: Topologically protected soft mechanical edges

- **brief:** Find soft motions along the edge of a spring network caused by its overall arrangement when links just balance possible motions.
- **description:** Can a network of springs with just enough links to constrain its motions have an edge that moves easily because of the overall pattern of connections, even after small local changes?
- **scenario:** I connect points with springs so the number of constraints balances the possible motions. One edge can still move almost freely. Could the overall arrangement of the network explain why this motion survives small changes near the edge?

## What this version tests

Vocabulary mismatch under a specific research need. It does not assume dense search will win, and does not measure general user satisfaction. These author-designed paraphrases were rewritten without inspecting version-1 rankings, but are still informed by selected research topics and seed papers. They are not independently authored user queries.

All inclusion facets, nearby misses, seed papers and the four-development/eight-test topic split are inherited from version 1. Required constraints remain in the questions, expressed through their meaning instead of their research labels. No changes were selected based on which method performed better.

## Assessment and metrics

Pool top 10 from all three methods and all three formulations per topic, plus the independent seed. Deduplicate by arXiv ID; shuffle before showing full abstracts. Grade each topic-paper pair against the shared required facets. Topic titles, rubrics and paper text may name research methods; assessor context is separate from retrieval input.

Grades: 3 directly addresses every required facet; 2 substantially addresses the need with a minor limitation; 1 background or misses a required facet; 0 unrelated. Blank is unjudged, not zero. Record a reason and assessor for each grade. Consult full papers for uncertain abstracts. No grades or winners are invented by collection.

Primary metric: nDCG@10, separately by brief/description/scenario on the test topics. Secondary: P@5/10 and MRR@5/10. Report paired differences across topics and uncertainty intervals. Formulations are paired within topics, not 36 independent research needs. Known-anchor hits are a separate discovery diagnostic. Pooled recall is not corpus recall.

The scorer compares description/scenario with the brief wording within this version. These are sensitivity checks rather than technical-versus-plain comparisons. Comparing nDCG across version 1 and version 2 requires first sharing judgments over their combined pool, since separate pools can have different ideal rankings.

For full metric definitions, independence limitations, optional exact-neighbor diagnostics and grading protocol, see [version-1 protocol](../niche_v1/README.md#frozen-protocol). This version uses brief rather than technical as the reference formulation. The small, researcher-authored set remains a diagnostic pilot. Keep earlier broad-topic tests as a separate use case.

## Run

```bash
.venv/bin/python scripts/evaluate_niche.py collect --topics evaluation/niche_v2/topics.json --output reports/niche_v2
# Fill reports/niche_v2/judgments.csv using reports/niche_v2/judging/
.venv/bin/python scripts/evaluate_niche.py score --output reports/niche_v2
```

Collection preserves existing judgments and resumes saved API responses. It writes the frozen topics, model/configuration provenance, raw scores and timings. Existing API behavior saves each search run in its evaluation database. The cross-encoder remains unavailable; no reranker results are simulated.

## Research sources

These preselected sources anchor existence of each research need. They are not an exhaustive relevance set, and are not automatically graded positive. Each is present in the canonical local corpus.

- N01: [Certified removal from linear models](https://arxiv.org/abs/2106.15093)
- N02: [Denoising from single noisy observations](https://arxiv.org/abs/1811.10980)
- N03: [Reconstructing private inputs from gradients](https://arxiv.org/abs/1906.08935)
- N04: [Combining fine-tuning directions in weight space](https://arxiv.org/abs/2212.04089)
- N05: [Transport-based adaptation without target labels](https://arxiv.org/abs/1507.00504)
- N06: [Prediction coverage under covariate shift](https://arxiv.org/abs/1904.06019)
- N07: [Adapting with unlabeled test data alone](https://arxiv.org/abs/2006.10726)
- N08: [Long-range message bottlenecks in graphs](https://arxiv.org/abs/2006.05205)
- N09: [Laser-noise cancellation with delayed links](https://arxiv.org/abs/2107.08174)
- N10: [Lensing of unresolved stars in Andromeda](https://arxiv.org/abs/astro-ph/0004254)
- N11: [Nonthermal revivals from special eigenstates](https://arxiv.org/abs/1711.03528)
- N12: [Topologically protected soft mechanical edges](https://arxiv.org/abs/1308.0554)

## Current assessment status

The collected run has now been assessed with provisional single-assessor automated labels. See [results and limitations](../../reports/niche_v2/report.md). The original blank worksheet is preserved in reports/niche_v2/assessment/judgments.blank.csv. No independent human validation has been performed.
