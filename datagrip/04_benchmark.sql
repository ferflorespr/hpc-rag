-- The publisher runs this file inside its transaction. No corpus or query text.
CREATE TABLE IF NOT EXISTS secure_rag.health_benchmarks (
    report_id text NOT NULL CHECK (report_id ~ '^[0-9a-f]{64}$'),
    recorded_at timestamptz NOT NULL DEFAULT now(),
    backend text NOT NULL CHECK (backend IN ('cpu','mpi','mps','cuda')),
    chunks integer NOT NULL,
    batch text NOT NULL CHECK (batch IN ('benign','targeted')),
    scan_mode text NOT NULL CHECK (scan_mode IN ('off','sequential','parallel')),
    seed bigint NOT NULL,
    poison_rate double precision NOT NULL,
    ranks integer NOT NULL,
    threads_per_rank integer NOT NULL,
    k integer NOT NULL,
    queries integer NOT NULL,
    qps double precision NOT NULL,
    retrieval_p50_ms double precision NOT NULL,
    retrieval_p95_ms double precision NOT NULL,
    pipeline_p50_ms double precision NOT NULL,
    pipeline_p95_ms double precision NOT NULL,
    mean_overhead_ms double precision,
    recall_at_k double precision NOT NULL,
    exposed_queries integer NOT NULL,
    bypassed_queries integer,
    filter_asr double precision,
    target_asr double precision,
    retrieved_tpr double precision,
    retrieved_fpr double precision,
    corpus_tpr double precision NOT NULL,
    corpus_fpr double precision NOT NULL,
    PRIMARY KEY (report_id, backend, chunks, batch, scan_mode)
);
ALTER TABLE secure_rag.health_benchmarks ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON secure_rag.health_benchmarks FROM PUBLIC, anon, authenticated;
