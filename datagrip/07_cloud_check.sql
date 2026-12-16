-- Run in DataGrip or the Supabase SQL Editor. Select schema secure_rag in the table browser.
SELECT 'incident_chunks' AS table_name, count(*) FROM secure_rag.incident_chunks
UNION ALL SELECT 'health_benchmarks', count(*) FROM secure_rag.health_benchmarks
UNION ALL SELECT 'health_runs', count(*) FROM secure_rag.health_runs
UNION ALL SELECT 'detector_benchmarks', count(*) FROM secure_rag.detector_benchmarks
UNION ALL SELECT 'health_chunks', count(*) FROM secure_rag.health_chunks;

SELECT coalesce(category, 'Clean') AS source, count(*) AS chunks,
       count(*) FILTER (WHERE rules_flagged) AS rules_flagged,
       count(*) FILTER (WHERE combined_flagged) AS combined_flagged
FROM secure_rag.health_chunks
WHERE run_id = (SELECT max(id) FROM secure_rag.health_runs)
GROUP BY category ORDER BY source;

SELECT * FROM secure_rag.detector_benchmarks
WHERE run_id = (SELECT max(id) FROM secure_rag.health_runs)
ORDER BY chunks, batch, detector, scan_mode;
