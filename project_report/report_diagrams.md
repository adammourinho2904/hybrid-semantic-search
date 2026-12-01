# Report diagrams and Mermaid source

The five Chapter 3 diagrams appear below in report order. Each rendered figure is followed by its copyable Mermaid source.

## Figure 3.1 · Implemented system architecture

![Reader and evaluator interfaces, FastAPI, BM25S, Qdrant, SQLite, and optional Gemini](diagrams/architecture.svg)

### Mermaid source

```text
flowchart TB
    Reader["Reader interface"] --> API["FastAPI search service"]
    Lab["Evaluation lab"] --> API
    API --> Sparse["BM25S<br/>Sparse keyword index"]
    API --> Dense["CPU query encoder<br/>Qwen3 or SPECTER2"]
    Dense --> Vec["Qdrant<br/>Matching vector collection"]
    API --> Meta["SQLite<br/>Paper metadata and lookup indexes"]
    API --> Eval["SQLite<br/>Saved runs and relevance grades"]
    API -. "Optional rewrite request" .-> Gemini["Gemini API"]
```

## Figure 3.2 · Logical evaluation data model

![Relationships among queries, runs, ranked papers, papers, and relevance judgments](diagrams/evaluation-data.svg)

### Mermaid source

```text
erDiagram
    QUERY ||--o{ RUN : records
    QUERY ||--o{ JUDGMENT : receives
    RUN ||--o{ RANKED_PAPER : includes
    PAPER ||--o{ RANKED_PAPER : identifies
    PAPER ||--o{ JUDGMENT : is_assessed
    QUERY {
        string id PK
        string text
        string intent
    }
    RUN {
        string id PK
        string query_id FK
        json data
    }
    RANKED_PAPER {
        string method
        int position
        string doc_id
        float score
    }
    PAPER {
        string doc_id PK
        string title
        string abstract
    }
    JUDGMENT {
        string query_id PK
        string doc_id PK
        int grade
    }
```

## Figure 3.3 · Offline indexing and vector ingestion

![arXiv metadata preparation, canonical paper IDs, sparse indexing, and vector ingestion](diagrams/offline-indexing.svg)

### Mermaid source

```text
flowchart TB
    Snapshot["arXiv metadata snapshot"] --> Rows["Source rows<br/>3,215,335"]
    Rows --> Sparse["Build BM25S scores and<br/>source-position ID map"]
    Rows --> Canonical["Retain final occurrence per ID<br/>3,215,242 canonical papers"]
    Canonical --> Meta["Save paper metadata<br/>and build lookup indexes"]
    Canonical --> Vector["Encode titles and abstracts<br/>with versioned model settings"]
    Canonical --> Mask["Build sparse eligibility mask"]
    Vector --> Chunk["Verify embedding chunks<br/>and paper identifiers"]
    Chunk --> Q["Ingest vectors and filter<br/>payloads into Qdrant"]
```

## Figure 3.4 · Research search and result assembly

![Query validation, keyword and dense retrieval, rank fusion, and title or author lookup](diagrams/research-search.svg)

### Mermaid source

```text
flowchart TB
    Input["Research query, model and filters"] --> Valid["Validate input and resolve eligibility"]
    Valid --> BM["BM25S tokenization<br/>and sparse retrieval"]
    Valid --> Dense["Encode query<br/>and search Qdrant"]
    Valid --> Lookup["Look up exact title<br/>and author matches"]
    BM --> RRF["Combine sparse and dense ranks<br/>using reciprocal rank fusion"]
    Dense --> RRF
    RRF --> Order["Apply requested ordering<br/>or optional hybrid recency boost"]
    BM --> Order
    Dense --> Order
    Order --> Result["Hydrate visible papers<br/>and return three ranked lists"]
    Lookup --> Result
    Result --> UI["Display rankings and<br/>separate lookup matches"]
```

## Figure 3.5 · Optional query reformulation and fallback

![Sequence of original retrieval, Gemini rewriting, and assisted search or fallback](diagrams/reformulation-sequence.svg)

### Mermaid source

```text
sequenceDiagram
    actor Reader
    participant UI as Reader interface
    participant API as FastAPI
    participant G as Gemini
    participant Q as Qdrant
    Reader->>UI: Search with rewrite enabled
    UI->>API: Submit original query
    API-->>UI: Original rankings and run ID
    UI->>API: Request rewrite by run ID
    opt Eligible run and cache miss
        API->>G: Send original query
        G-->>API: Rewrite or provider error
    end
    alt Valid changed rewrite
        API->>Q: Search with rewritten vector
        Q-->>API: Dense candidates
        Note over API: Fuse with original BM25S candidates
        API-->>UI: Assisted ranking and rewrite
    else Skipped, unchanged or failed
        API-->>UI: Original results remain visible
    end
```
