-- Latest published experiment. Remove the scan_mode and chunks filters to see all combinations.
SELECT backend, chunks, batch, scan_mode, queries, qps,
       retrieval_p50_ms, retrieval_p95_ms, pipeline_p95_ms, mean_overhead_ms,
       recall_at_k, exposed_queries, bypassed_queries, filter_asr, target_asr,
       retrieved_tpr, retrieved_fpr, corpus_tpr, corpus_fpr
FROM secure_rag.health_benchmarks
WHERE report_id = (
    SELECT report_id FROM secure_rag.health_benchmarks
    ORDER BY recorded_at DESC, report_id LIMIT 1
)
  AND scan_mode = 'parallel'
  AND chunks = 500000
ORDER BY batch, backend;
