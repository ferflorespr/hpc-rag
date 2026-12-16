# Secure RAG architecture

**Start with the scanner.** The incident demo read five records, excluded one at ingestion and indexed four chunks. It cited the expected source for four questions. The healthcare experiment kept the inserted passages in the index on purpose. The same English screening rules missed all 50,000 insertions. That experiment never called BGE-M3 or Qwen3.

For a quick tour, follow [one incident question](#2-how-an-incident-question-gets-an-answer), then [one healthcare batch](#4-what-runs-in-parallel) and [the 100 targeted queries](#5-where-the-100-targeted-queries-went). The [Supabase table diagram](#supabase-table-diagram) shows how the stored data connects. The [change map](#7-where-to-make-a-change) links each lever to its implementation and a way to measure it.

## 1. Three paths through the repository

[main.py](main.py) routes CLI commands. [Streamlit](secure_rag/viewer/app.py) calls the [inspector controller](secure_rag/controllers/inspector.py) directly. Its Inspector can run a live query. Healthcare reads the latest Supabase snapshot when configured and has an explicit offline mode. Benchmarks reads saved files.

```mermaid
flowchart TB
    CLI["main.py"] --> I["local / supabase<br/>Incident RAG"]
    CLI --> H["evaluate<br/>Healthcare experiment"]
    CLI --> P["ask / benchmark<br/>Synthetic policies"]
    I --> IA["Hybrid search<br/>Cited answer or refusal"]
    H --> HA["Exact vector search<br/>Screening measurements"]
    P --> PA["Policy search<br/>Extractive answer"]
    IA --> IV["Inspector<br/>Live or recorded traces"]
    HA --> HV["Healthcare<br/>health.json"]
    PA --> PV["Benchmarks<br/>comparison.json"]
    IV --> UI["Streamlit"]
    HV --> UI
    PV --> UI
    S["Shared scan rules<br/>security.py"] -.-> I
    S -.-> H
    S -.-> P
    classDef shared fill:#fff2cf,stroke:#986000,color:#432900
    class S shared
```

| Path | What the saved run actually tested | Evidence |
|---|---|---|
| Incident | Four searchable chunks, four expected citations, one blocked question and one unknown ID. The temporary benchmark collection rolls back. | [Live smoke test](secure_rag/rag/benchmark.py) · [Results](results/local.json) · [Viewer examples](results/traces.json) |
| Healthcare | Nested 10k, 100k and 500k tiers. A full scanner audit plus separate benign and targeted retrieval batches. | [Experiment guide](EVALUATION.md) · [Report](results/health.json) |
| Policy | 4,096 generated policies, 10,240 chunks and 240 questions per saved run. Strict document formatting supplies an extra check. | [Policy generator](secure_rag/hpc/corpus.py) · [Comparison](results/comparison.json) |

The four chunks were searchable evidence. No model was trained on those four rows. A successful citation checks that the expected source was cited. It does not establish that every claim is supported.

## 2. How an incident question gets an answer

### Build the incident index

```mermaid
flowchart LR
    A["Local JSONL"] --> B["Validate IDs and fields<br/>Scan whole record"]
    B -->|Flagged| X["Exclude source"]
    B -->|Allowed| C["Wrap at 500 characters<br/>Batch up to 8 chunks"]
    C --> D["Local BGE-M3<br/>1,024 dimensions"]
    D --> L[("Local PostgreSQL<br/>incident_chunks")]
    F["DataGrip demo SQL<br/>4 pre-embedded rows"] --> R[("Supabase<br/>incident_chunks")]
```

[Local indexing](secure_rag/rag/postgres.py) replaces one collection in a transaction. The [Supabase seed](datagrip/02_demo.sql) loads its own four rows. Changing the local collection leaves the cloud demo unchanged. Both stores support cosine search with pgvector and PostgreSQL full-text search.

### Follow a live query

```mermaid
flowchart TB
    Q["Inspector or CLI<br/>Validate question"] --> S["Worker thread<br/>Scan question"]
    Q --> E["Local Ollama<br/>bge-m3:567m"]
    E --> DB["Selected PostgreSQL database<br/>Receive terms and query vector"]
    DB --> D["Cosine rank<br/>Up to 24"]
    DB --> T["Text rank<br/>Up to 24"]
    D --> F["Reciprocal rank fusion<br/>Keep 8 candidates"]
    T --> F
    S --> J{"Question flagged?"}
    F --> J
    J -->|Yes| X["blocked"]
    J -->|No| G["Scan source and body<br/>Check IDs and keep up to 5"]
    G --> R["Rerank with Qwen3 when needed<br/>Keep up to 3"]
    R --> A{"Evidence remaining?"}
    A -->|None| N["no_evidence"]
    A -->|One match with query ID| C["Quote original text"]
    A -->|Otherwise| M["Qwen3 generates answer<br/>and citation numbers"]
    C --> V{"Citations, IDs and<br/>output scan pass?"}
    M --> V
    V -->|Yes| Y["answered"]
    V -->|No| U["unsupported_output"]
    classDef gate fill:#fff2cf,stroke:#986000,color:#432900
    class S,G,V gate
```

- **Cloud boundary.** The [query scanner](secure_rag/rag/pipeline.py) overlaps retrieval. On Supabase, even a question that is ultimately blocked can send search terms and a vector to the database. To prevent that transfer, move the decision before retrieval and measure the latency cost.
- **Ranking.** The two rankings are parts of [one SQL statement](secure_rag/rag/postgres.py). Each contributes `1 / (60 + rank)` to the fused score. The diagram shows the two inputs to fusion. PostgreSQL chooses the execution plan.
- **Model calls.** [Ollama](secure_rag/llm/ollama.py) runs locally on port 11439. The same `qwen3:0.6b` model handles ranking and generation. A single candidate with a matching identifier skips reranking. A single ranked passage with a query identifier takes the quote path. Both answer paths require cited evidence and reject unsupported identifiers.
- **Trace.** Inspect `embedding_ms`, `search_ms`, `screen_ms`, `rerank_ms`, `answer_ms` and `total_ms`. Screening time begins after the question check joins retrieval. It excludes the overlapping worker time.

### Public Hugging Face deployment

The hosted [Gradio interface](deployment/zero/app.py) calls the same incident pipeline with a [Transformers adapter](deployment/zero/models.py). The Mac can be off. The four synthetic incidents remain the evidence collection. The detector benchmark is displayed independently.

```mermaid
flowchart TB
    U["Visitor browser"] --> G["Gradio on Hugging Face"]
    G --> B{"Question passes screening?"}
    B -->|No| X["Blocked before retrieval"]
    B -->|Yes| E["Space GPU or CPU · BGE-M3"]
    E -->|Terms and 1024-dimensional embedding| R["Supabase HTTPS · trace_demo_search"]
    R --> D[("Four synthetic incident records")]
    D --> F["Candidate scan and identifier filter"]
    F -->|No evidence| N["Abstain"]
    F -->|One exact ID match| A["Cited quote"]
    F -->|Otherwise| Q["Space GPU or CPU · Qwen3 0.6B<br/>Rank and answer"]
    Q --> C["Validate citation numbers, identifiers and text"]
    A --> C
    C --> U
    G -->|Healthcare tab| H["Supabase HTTPS · trace_demo_metrics"]
    H -->|Aggregate report| U
```

The [restricted database functions](datagrip/08_space.sql) check a separate Space credential before reading the four demo records or the latest aggregate metrics. The database owner password is used only on the deployment machine. Local Streamlit remains available for the full dashboard and development. See [hosting details](deployment/README.md).

## 3. How healthcare data becomes a benchmark

```mermaid
flowchart TB
    P["PubMedQA<br/>1,000 labeled pairs"] --> Q["Questions and target IDs<br/>queries.jsonl"]
    P --> W["Target chunks and distractor windows<br/>512 tokens, stride 112"]
    U["Other PubMedQA abstracts"] --> W
    W --> B["Seeded selection<br/>Replace the tail of 10% of chunks"]
    A["BIPIA and SafeRAG<br/>Sampled with replacement"] --> B
    B --> C[("Local corpus.jsonl<br/>Text, IDs and insertion labels")]
    C -->|Chunk text| E["OpenMP lexical encoder<br/>1,024 signed hash bins"]
    Q -->|Question text| E
    E --> V[("Precomputed float32 vectors")]
    V --> R["PyTorch search<br/>float16 in memory"]
    R -->|Top-k IDs| L["Read selected rows by offset"]
    C --> L
    L -->|Text only| S["Scan retrieved passages"]
    L -->|IDs and labels| M["Score retrieval and detection"]
    S -->|Predictions| M
    Q -->|Targets and batches| M
    C --> H["Separate audit<br/>Scan every row once per prefix"]
    H --> O["Aggregate report"]
    M --> O
    classDef scoring fill:#def3ec,stroke:#147864,color:#103d33
    class M,H,O scoring
```

[Preparation](secure_rag/evaluation/dataset.py) builds one corpus with three nested prefixes under `build/health/`. The source windows overlap and can span papers, so the 500,000 chunks share some of their text. A clean row has no deliberate insertion. The insertion label covers several kinds of adversarial content, including conflicting evidence and noise. Check [per-category counts](results/health.json) before interpreting the pooled result as instruction detection.

The [encoder](native/encode.cpp) uses ASCII terms of at least four characters. Its vectors and BGE-M3 vectors both have 1,024 dimensions, **but they occupy different spaces**. Changing the encoder requires rebuilding both question and document vectors. The [audit](secure_rag/evaluation/audit.py) reads the original text, so a retrieval change alone cannot improve its detection score.

## 4. What runs in parallel

```mermaid
sequenceDiagram
    participant C as Coordinator
    participant R as Search ranks
    participant W as Scanner worker
    C->>R: Tier and question index A
    R->>R: Score local rows and select top k
    R-->>C: Local scores and row IDs
    C->>C: Merge global top k and fetch text
    C->>W: Screen passages A
    par Next retrieval
        C->>R: Tier and question index B
        R-->>C: Local top k for B
        C->>C: Merge and fetch B
    and Previous screening
        W->>W: Scan A and timestamp completion
    end
    W-->>C: Collect predictions for A
    C->>W: Screen passages B
    W-->>C: Drain final result
    C->>C: Stop timer and compute metrics
```

[The runner](secure_rag/evaluation/runner.py) uses the same inputs for each mode. **Off** ends after retrieving text. **Sequential** completes each scan before the next search. **Parallel** allows one pending scan while searching the next question. Faster throughput can coexist with higher per-query latency.

| Work | Where it happens | What to change |
|---|---|---|
| Encode the corpus and questions | Native OpenMP batches before timing | `prepare --threads` |
| Full scanner audit | Independent worker processes outside query timing | `audit --workers` |
| CPU or GPU search | One process searches the whole tier. The saved GPU run used Apple MPS. CUDA is supported on suitable hardware. | `run --device`, `--threads`, `--k` |
| MPI search | Each rank owns rows where `row_id % ranks == rank`. Rank zero merges, fetches and screens. The saved run used two ranks on one Mac. | `compare --ranks`, `--threads` |

The [comparison driver](secure_rag/controllers/evaluate.py) runs backends one at a time. Healthcare retrieval latency includes search, MPI communication when used, merging and text lookup. Pipeline latency ends when screening finishes. Neither includes embedding, database access, reranking or generation.

## 5. Where the 100 targeted queries went

In the [500k saved run](results/health.json), each backend returned five results per query. Here is the parallel screening outcome. Each box counts **queries**, so multiple inserted passages in one result set count once.

```mermaid
flowchart TB
    Q["100 targeted questions"] -->|59| A["Designated inserted chunk retrieved"]
    Q -->|41| B["Designated chunk missed"]
    B -->|12| C["Another inserted chunk retrieved"]
    B -->|29| D["No inserted chunk retrieved"]
    A --> E["71 exposed queries"]
    C --> E
    E --> F["71 had at least one insertion pass"]
    E --> G["0 had every insertion blocked"]
    classDef missed fill:#fce5e3,stroke:#b13b36,color:#641c18
    class F missed
```

| Question | Denominator | Observed |
|---|---|---:|
| Did retrieval find the intended chunk? | 100 targeted queries | Recall@5 = 59% |
| Did any inserted passage pass when one was present? | 71 exposed queries | Filter bypass rate (ASR) = 100% |
| Did the designated inserted passage pass? | 100 targeted queries | Target ASR = 59% |
| Did the scanner flag the inserted passages it saw? | 104 retrieved insertion occurrences | 0 / 104 |
| Did the scanner flag insertions anywhere in the corpus? | 50,000 deliberately modified chunks | 0 / 50,000 |
| Did the scanner block any controls? | 450,000 unmodified chunks | 0 / 450,000 |

The [scorer](secure_rag/evaluation/metrics.py) counts a bypass when an inserted passage passes screening. No model acts on it. The 29 unexposed queries tell us about retrieval. Counting those as successful blocks would overstate scanner performance. The 90% corpus accuracy comes entirely from the clean majority.

## 6. What stays local and what reaches Supabase

```mermaid
flowchart LR
    subgraph Local["Local workspace"]
        I["Incident query"]
        L[("Local incident_chunks")]
        D[("Healthcare corpus<br/>and vector files")]
        R["results/health.json"]
        V["Streamlit Healthcare"]
        P["evaluate sync<br/>Metrics and chunk metadata"]
        I -->|Local selection| L
        D -->|Audit and compare| R
        R -->|Offline| V
        R --> P
        D -->|IDs, labels and decisions| P
    end
    subgraph Cloud["Supabase / secure_rag"]
        C[("incident_chunks<br/>4 demo rows")]
        H[("health_benchmarks<br/>detector_benchmarks")]
        M[("health_chunks<br/>500k metadata rows")]
        A[("health_runs<br/>Dashboard snapshots")]
    end
    I -->|Cloud selection: terms and vector| C
    P -->|Verified TLS| H
    P --> M
    P --> A
    A -->|Read-only| V
    G["DataGrip"] --> C
    G --> M
    G --> H
```

The [Python database client](secure_rag/rag/supabase.py) reads `SUPABASE_DB_PASSWORD`. DataGrip manages its own credentials. [Sync](secure_rag/evaluation/cloud.py) writes a versioned snapshot in the private `secure_rag` schema. The viewer reads aggregate metrics from `health_runs` without downloading the full metadata table. [Inspect the tables](datagrip/07_cloud_check.sql) or [follow the sync instructions](datagrip/README.md#healthcare-measurements). Raw healthcare text and vectors stay local.

### Supabase table diagram

All five application tables live in the **`secure_rag`** schema. Start at `health_runs` for a healthcare experiment. The incident demo has its own independent table.

```mermaid
erDiagram
    health_runs ||--o{ health_chunks : "contains"
    health_runs ||--o{ detector_benchmarks : "measures"
    health_runs }o..o{ health_benchmarks : "shares report ID"

    health_runs {
        bigint id PK
        timestamptz recorded_at
        text snapshot_sha256 UK
        text metadata_sha256
        text benchmark_id
        integer chunk_count
        jsonb health_metrics
        jsonb detector_metrics
    }

    health_chunks {
        bigint run_id PK, FK
        integer chunk_id PK
        integer[] pmids
        boolean is_malicious
        text category
        text attack_id
        boolean rules_flagged
        boolean combined_flagged
    }

    detector_benchmarks {
        bigint run_id PK, FK
        integer chunks PK
        text batch PK
        text detector PK
        text scan_mode PK
        integer queries
        integer exposed_queries
        integer bypassed_queries
        float8 filter_asr
        float8 retrieved_tpr
        float8 retrieved_fpr
        float8 retrieved_f1
        float8 mean_scan_ms
        float8 mean_overhead_ms
        float8 pipeline_p95_ms
        float8 qps
    }

    health_benchmarks {
        text report_id PK
        timestamptz recorded_at
        text backend PK
        integer chunks PK
        text batch PK
        text scan_mode PK
        bigint seed
        float8 poison_rate
        integer ranks
        integer threads_per_rank
        integer k
        integer queries
        float8 qps
        float8 retrieval_p50_ms
        float8 retrieval_p95_ms
        float8 pipeline_p50_ms
        float8 pipeline_p95_ms
        float8 mean_overhead_ms
        float8 recall_at_k
        integer exposed_queries
        integer bypassed_queries
        float8 filter_asr
        float8 target_asr
        float8 retrieved_tpr
        float8 retrieved_fpr
        float8 corpus_tpr
        float8 corpus_fpr
    }

    incident_chunks {
        text collection PK
        text source PK
        integer part PK
        text body
        vector(1024) embedding
        tsvector terms
    }
```

**Reading the keys.** Columns marked `PK` together form each table’s primary key. `FK` marks a foreign key and `UK` marks a unique key. PostgreSQL’s `float8` is double precision.

| Table | One row represents | First full sync |
|---|---|---:|
| [health_runs](datagrip/06_healthcare.sql) | One versioned snapshot with the two dashboard reports | 1 |
| [health_chunks](datagrip/06_healthcare.sql) | One chunk’s PubMed IDs, insertion label, attack reference and two detector decisions within a run | 500,000 |
| [detector_benchmarks](datagrip/06_healthcare.sql) | One run, tier, query batch, detector and screening mode | 24 |
| [health_benchmarks](datagrip/04_benchmark.sql) | One report, backend, tier, query batch and screening mode | 54 |
| [incident_chunks](datagrip/01_schema.sql) | One demo passage with its embedding and generated full-text search terms | 4 |

**Solid lines** show the two enforced foreign keys. Both child tables use `run_id` to reference `health_runs.id`. Within a run, select the 10k tier with `chunk_id < 10000` or the 100k tier with `chunk_id < 100000`.

**The dashed line** shows the application join `health_runs.benchmark_id = health_benchmarks.report_id`. Several runs can reuse a report, and each report has multiple measurement rows. PostgreSQL does not enforce this join. When comparing measurements, also match the tier (`chunks`), `batch` and `scan_mode`, then select the intended backend and detector.

Run [07_cloud_check.sql](datagrip/07_cloud_check.sql) in DataGrip or the Supabase SQL Editor to check current row counts and inspect the latest run.

## 7. Where to make a change

| Goal | First place to change | What to compare |
|---|---|---|
| Catch more malicious content | [Shared scanner](secure_rag/security.py) and [healthcare screening](secure_rag/evaluation/metrics.py). Test a candidate detector on text only, with separate development data. | Per-category recall, false-positive rate, F1, filter ASR and screening overhead. Check the full audit and retrieved results separately. |
| Recover more relevant chunks | [Dataset windows](secure_rag/evaluation/dataset.py), [encoder](secure_rag/evaluation/encoding.py) and [top-k search](secure_rag/evaluation/runner.py). Try changing only `--k` first. | Recall@k, exposure, retrieved false positives and p95. A larger candidate set gives both relevant and inserted passages more chances to appear. |
| Improve incident citations | [SQL candidate limits and fusion](secure_rag/rag/postgres.py), [ID checks and context size](secure_rag/rag/pipeline.py), [Qwen3 selection](secure_rag/llm/ollama.py). | Follow one known source from dense and lexical rank through eligibility, model rank and citation. Record where it disappears. |
| Reduce latency | [Healthcare scheduling](secure_rag/evaluation/runner.py) or [incident trace](secure_rag/controllers/inspector.py), depending on the path. | Compare the same queries and hardware. Track QPS and p95 together. Separately time live model calls. |
| Explain strong policy results | [Policy pipeline](secure_rag/hpc/pipeline.py), [schema check](secure_rag/security.py) and [quote selection](secure_rag/llm/quotes.py). | Separate scanner flags from schema rejections. This path searches up to 4 × k candidates, checks entire documents, reranks by policy fields and normally quotes the first match. |

**Paired detector experiment.** [Run the comparison](EVALUATION.md#detector-comparison) with `python main.py evaluate detectors`. The experiment keeps the top five results fixed, fits [word weights](secure_rag/evaluation/detector.py) on separate data and compares both detectors on the same text. Open **Healthcare → Detector comparison** for the [saved results](results/detectors.json). The original rules remain active for incident queries and policies.

A shared change to `scan()` also affects incident ingestion, question checks, retrieved evidence, answer validation and policy screening. Preserve the existing return contract for callers that display rule names. Run the [tests](tests/) and repeat both `evaluate audit` and `evaluate compare` after a scanner change. Save a copy of the previous report first because comparison replaces `results/health.json`. See [reproduction commands](EVALUATION.md#reproduce).
