# Text Preprocessing for BM25S and Qwen

This guide describes the preprocessing actually implemented in this project, checked against the indexing notebook, Qwen generation helpers, and backend on 29 October 2026.

BM25S and Qwen use different representations. BM25S converts text into lexical terms for sparse matching. Qwen keeps natural-language text and converts model tokens into a dense vector. We did not apply the BM25 stopword/stemming pipeline to Qwen inputs.

## 1. Comparison

| Step | BM25S documents | Qwen documents |
|---|---|---|
| Input fields | Title and abstract | Title and abstract |
| Basic cleanup | Replace newlines with spaces; strip leading/trailing whitespace | Collapse whitespace runs and strip leading/trailing whitespace |
| Input structure | `title + " " + title + " " + abstract` | `Title: {title}\nAbstract: {abstract}` |
| Manual lowercase conversion | BM25S tokenizer uses its default `lower=True` | None in our preprocessing |
| English stopword removal | Yes, `stopwords="en"` | No |
| Stemming | English PyStemmer | No |
| Lemmatization | No | No |
| Tokenization | BM25S regex-based lexical tokenizer | Pretrained Qwen tokenizer |
| Punctuation treatment | Delimiters according to the BM25S token pattern | Retained in the formatted input and handled by the pretrained tokenizer |
| Title weighting | Title repeated twice | Title included once, with a field label |
| Length limit | No explicit maximum document-token limit in our indexing notebook | Truncated to at most 1,024 model tokens |
| Padding | Not needed for transformer inference | Left padding within a batch, with attention masks |
| Final representation | Sparse BM25S index | One normalized 1,024-dimensional vector per paper |

Authors, categories, and dates are stored as metadata. They are not concatenated into either current document representation. Categories and submission year can restrict the searchable corpus in the full evaluation interface.

## 2. Data preparation versus text preprocessing

Paper identity and corpus selection are handled separately from cleaning the text.

The snapshot has **3,215,335 records** representing **3,215,242 unique papers**. Canonicalization retains the final source occurrence for a repeated arXiv ID and records its original source position.

Qwen generation uses canonical paper rows. The existing BM25S full index was built from all raw records; the backend applies a canonical-position mask during retrieval so earlier duplicate occurrences are ineligible. Its existing IDF and length statistics are not rebuilt by that mask.

The initial Qwen run selected an ML subset; the second run encoded its exact complement. Full search now covers their combined canonical corpus. Category/date selection is not a text-cleaning operation.

## 3. BM25S document preprocessing

Source: [bm25s_indexing.ipynb](bm25s_indexing.ipynb).

### 3.1 Extract and clean the fields

The notebook uses:

```python
title = doc.get("title", "").replace("\n", " ").strip()
abstract = doc.get("abstract", "").replace("\n", " ").strip()
text = title + " " + title + " " + abstract
```

Replacing newlines joins multiline titles and abstracts into continuous text. `.strip()` removes whitespace at the edges. This step does not explicitly collapse all internal spaces or remove LaTeX expressions, URLs, formulas, or HTML markup.

### 3.2 Repeat the title

The title appears twice to increase the influence of title terms:

```text
Title: Efficient Neural Networks
Abstract: We reduce the computation required for inference.

Text passed to BM25S:
Efficient Neural Networks Efficient Neural Networks We reduce the computation required for inference.
```

This is a term-frequency weighting heuristic. It also changes document length, so it is not equivalent to a formal separate-field BM25 score with a precise two-times multiplier. The BM25S path itself does not perform exact-title lookup. Since 6 November 2026, a separate normalized-title index supplies exact matches above the retrieval lists.

### 3.3 Tokenize, lowercase, remove stopwords, and stem

```python
stemmer = Stemmer.Stemmer("english")
tokens = bm25s.tokenize(
    texts,
    stopwords="en",
    stemmer=stemmer,
    show_progress=True,
)
```

We leave the tokenizer's lowercasing and token pattern at their library defaults. The installed tokenizer defaults to lowercasing and a word-token pattern of `r"(?u)\b\w\w+\b"`. Consequently, punctuation is generally a separator and single-character terms are excluded. Hyphenated technical expressions can become multiple terms; the original exact phrase is not preserved as a phrase feature.

The English stopword list removes common words, but it does not remove every word that a person might consider uninformative. Stemming reduces word forms to lexical stems; stems need not be valid dictionary words. We use stemming, not lemmatization.

For example, this output was checked using the project's installed tokenizer and stemmer:

```text
Input:
How can neural networks avoid forgetting previously learned tasks?

Tokens:
['how', 'can', 'neural', 'network', 'avoid', 'forget',
 'previous', 'learn', 'task']
```

Notice that `how` and `can` remain with this stopword configuration. Avoid claiming that the pipeline removes all common words or all question words.

### 3.4 Build the index

The tokenized corpus is passed to `bm25s.BM25().index(...)`. The index stores the sparse scoring representation and vocabulary. Its companion `doc_ids.json` maps numerical result positions to arXiv IDs.

The saved configuration uses the Lucene BM25 method and IDF, `k1=1.5`, and `b=0.75`. These are ranking parameters, not text-cleaning steps.

## 4. BM25S query preprocessing

Source: [backend.py](evaluation/backend.py).

The request validator strips outer whitespace and rejects an empty query. Retrieval then uses:

```python
tokens = bm25s.tokenize(
    [query],
    stopwords="en",
    stemmer=stemmer,
    return_ids=False,
    show_progress=False,
)
```

This matches the document tokenization's lowercasing, stopword removal, and stemming. Query text is not doubled. `return_ids=False` returns token strings for retrieval; it does not introduce a different linguistic preprocessing pipeline.

The backend retrieves eligible candidates and discards nonpositive-scoring entries. Canonical masks and positive-score filtering happen during/after retrieval, not during cleaning the query text.

## 5. Qwen document preprocessing

Sources: [qwen_subset_support.py](scripts/qwen_subset_support.py), [qwen_remaining_support.py](scripts/qwen_remaining_support.py), and [two-GPU generation notebook](qwen3_embedding_generation_remaining_2gpu.ipynb).

### 5.1 Normalize whitespace

The generation helpers clean titles and abstracts with:

```python
clean = lambda s: " ".join(str(s or "").split())
```

This converts missing/false-like values to an empty string, splits on whitespace, and rejoins with one space. It removes leading/trailing whitespace and collapses repeated spaces, tabs, and newlines inside the field.

For example:

```text
Before: "  Efficient\n Neural\tNetworks  "
After:  "Efficient Neural Networks"
```

The cleanup preserves case and lexical content. Our code does not manually strip punctuation, delete scientific notation, stem words, remove English stopwords, or expand abbreviations. Original LaTeX-like text remains unless affected by whitespace normalization.

### 5.2 Apply the document template

```python
def document_text(row):
    return f'Title: {row["title"]}\nAbstract: {row["abstract"]}'
```

Example:

```text
Title: Efficient Neural Networks
Abstract: We reduce the computation required for inference.
```

Whitespace inside each field has been normalized, but the template deliberately inserts a newline between the two labeled fields. The title appears once. Documents do not receive the query instruction.

This exact text is hashed as `embedding_text_sha256` in each paper's saved metadata. Later verification can reconstruct the text and check the hash, helping detect changes to the input formatting.

### 5.3 Use the pretrained tokenizer

Each GPU replica uses the pinned Qwen tokenizer with left padding:

```python
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
    revision=MODEL_REVISION,
    padding_side="left",
)

batch = tokenizer(
    texts,
    max_length=1024,
    truncation=True,
    padding=True,
    return_tensors="pt",
)
```

The tokenizer converts formatted natural-language text into the model's token IDs. We do not feed BM25 stems into Qwen. The token budget applies to the whole formatted input, not separately to title and abstract. Longer papers lose the part beyond that budget.

Padding makes examples in a batch compatible in shape. Attention masks distinguish padding from actual tokens. This is not the same as appending meaningful words to a paper.

### 5.4 Produce and normalize a vector

After inference, the code selects the hidden state at the **last non-padding token**, converts it to float32, and applies L2 normalization:

```python
pooled = last_token_pool(output.last_hidden_state, attention_mask).float()
vectors = torch.nn.functional.normalize(pooled, p=2, dim=1)
```

The resulting vectors are saved as float16 arrays. Pooling, L2 normalization, and float16 storage are representation/postprocessing steps; they are not operations that clean the input text. L2 normalization does not mean lowercasing or normalizing words.

The generation notebook creates one vector per paper. Its 10,000-paper chunks are checkpoint groups, not passages extracted from individual abstracts.

## 6. Qwen query preprocessing

Source: [dense_encoders.py](evaluation/dense_encoders.py).

After the request validator removes outer whitespace, the backend retains the original query's case, words, and punctuation. It adds this fixed instruction template:

```text
Instruct: Given a research question, retrieve scientific papers that address the question.
Query:{original_query}
```

Example:

```text
Instruct: Given a research question, retrieve scientific papers that address the question.
Query:How can neural networks avoid forgetting previously learned tasks?
```

The exact stored format has no inserted space after `Query:`. The tokenizer and model revision, 1,024-token maximum, pooling method, and L2 normalization match the document contract. Query inference runs in float32 on the local CPU; document inference used float16 on GPUs.

The instruction tells the pretrained model which retrieval task to perform. It does not run another LLM, generate synonyms, or rewrite the question. We have not enabled automatic query reformulation in the production search path.

## 7. Why the pipelines differ

BM25S needs a shared lexical vocabulary: lowercasing, stopword removal, and stemming reduce surface differences between indexed documents and queries. Its strengths include explicit terminology and rare technical terms. The same processing can also discard useful characters or distinctions, especially in short expressions.

Qwen uses the pretrained model's learned text representation. Preserving natural language gives it the context of the question and abstract, including function words, word order, and punctuation. Applying BM25 stemming and stopword removal to its inputs would change the representation contract and would require a separately evaluated experiment.

The pipelines are intentionally asymmetric in other ways too: BM25 repeats titles, while Qwen labels title and abstract; Qwen documents and queries use different task-appropriate templates. Matching query/document processing means using the correct contract for each role, not forcing every string through an identical template.

## 8. What we did not implement

Neither pipeline currently performs custom spelling correction, synonym expansion, abbreviation expansion, translation, domain-specific equation cleanup, or full-text PDF extraction. We do not explicitly lemmatize. Authors are not included in BM25S or Qwen document text. A separate author-name lookup now uses structured `authors_parsed` names and an FTS5 index; it normalizes accents, case, punctuation, and whitespace and verifies each hit against one individual name. Production LLM query reformulation is not enabled. Since 6 November 2026, exact-title lookup is a separate stage: it uses Unicode NFKC, case folding, and alphanumeric word/whitespace normalization, retaining word order and stopwords. It does not change either retrieval preprocessing pipeline.

Do not describe category filtering, deduplication, vector normalization, HNSW indexing, or RRF fusion as text-cleaning operations. They belong to corpus preparation, embedding postprocessing, indexing, and ranking respectively.

## 9. Presentation-ready explanation

> For BM25S, we replaced line breaks, combined the title twice with the abstract, and used English lowercasing, stopword removal, and stemming before building the sparse index. Queries receive the same lexical tokenization. For Qwen, we normalized whitespace while preserving the original language, formatted the title and abstract with labels, and used the pretrained tokenizer with a 1,024-token limit. We pooled the last non-padding token and normalized the embedding. Queries receive a fixed retrieval instruction rather than lexical stemming or automatic reformulation.
