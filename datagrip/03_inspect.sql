-- Browse the screened demo without rendering thousands of vector coordinates.
SELECT current_database(), current_user, extversion AS pgvector_version
FROM pg_extension WHERE extname = 'vector';

SELECT collection, source, part, body, extensions.vector_dims(embedding) AS dimensions
FROM secure_rag.incident_chunks ORDER BY source, part;

-- Find the records most similar to the invoice incident.
SELECT other.source, round((1 - (other.embedding OPERATOR(extensions.<=>) ref.embedding))::numeric, 4) AS similarity
FROM secure_rag.incident_chunks AS ref
CROSS JOIN secure_rag.incident_chunks AS other
WHERE ref.source = 'INC-1042' AND ref.part = 0 AND other.source <> ref.source
ORDER BY similarity DESC;

SELECT source, body FROM secure_rag.incident_chunks
WHERE terms @@ plainto_tsquery('simple', '192.0.2.72');
