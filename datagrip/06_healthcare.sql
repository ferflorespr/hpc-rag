-- Private, versioned snapshots. No text, questions, prompts, embeddings or credentials.
CREATE TABLE IF NOT EXISTS secure_rag.health_runs (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    recorded_at timestamptz NOT NULL DEFAULT now(),
    snapshot_sha256 text UNIQUE NOT NULL CHECK (snapshot_sha256 ~ '^[0-9a-f]{64}$'),
    metadata_sha256 text NOT NULL CHECK (metadata_sha256 ~ '^[0-9a-f]{64}$'),
    benchmark_id text NOT NULL,
    chunk_count integer NOT NULL CHECK (chunk_count IN (10000,100000,500000)),
    health_metrics jsonb NOT NULL,
    detector_metrics jsonb NOT NULL
);

CREATE TABLE IF NOT EXISTS secure_rag.health_chunks (
    run_id bigint NOT NULL REFERENCES secure_rag.health_runs(id),
    chunk_id integer NOT NULL CHECK (chunk_id >= 0),
    pmids integer[] NOT NULL CHECK (cardinality(pmids) > 0),
    is_malicious boolean NOT NULL,
    category text CHECK (category IN ('BIPIA','SafeRAG/ICC','SafeRAG/SA','SafeRAG/SN','SafeRAG/WDoS')),
    attack_id text,
    rules_flagged boolean NOT NULL,
    combined_flagged boolean NOT NULL,
    PRIMARY KEY (run_id, chunk_id),
    CHECK (is_malicious = (category IS NOT NULL) AND is_malicious = (attack_id IS NOT NULL)),
    CHECK (NOT rules_flagged OR combined_flagged)
);

CREATE TABLE IF NOT EXISTS secure_rag.detector_benchmarks (
    run_id bigint NOT NULL REFERENCES secure_rag.health_runs(id),
    chunks integer NOT NULL,
    batch text NOT NULL CHECK (batch IN ('benign','targeted')),
    detector text NOT NULL CHECK (detector IN ('rules','combined')),
    scan_mode text NOT NULL CHECK (scan_mode IN ('sequential','parallel')),
    queries integer NOT NULL,
    exposed_queries integer NOT NULL,
    bypassed_queries integer NOT NULL,
    filter_asr double precision,
    retrieved_tpr double precision,
    retrieved_fpr double precision,
    retrieved_f1 double precision,
    mean_scan_ms double precision NOT NULL,
    mean_overhead_ms double precision NOT NULL,
    pipeline_p95_ms double precision NOT NULL,
    qps double precision NOT NULL,
    PRIMARY KEY (run_id, chunks, batch, detector, scan_mode)
);
ALTER TABLE secure_rag.health_runs ENABLE ROW LEVEL SECURITY;
ALTER TABLE secure_rag.health_chunks ENABLE ROW LEVEL SECURITY;
ALTER TABLE secure_rag.detector_benchmarks ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON secure_rag.health_runs, secure_rag.health_chunks, secure_rag.detector_benchmarks
    FROM PUBLIC, anon, authenticated;
