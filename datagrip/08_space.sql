-- Installed by deployment/deploy.py. Keep secure_rag outside the exposed API schemas.
-- A second header authenticates the Space. Only its SHA-256 is stored in this function.
CREATE OR REPLACE FUNCTION secure_rag.trace_authorized()
RETURNS boolean LANGUAGE sql STABLE SET search_path = pg_catalog, pg_temp AS $$
  SELECT coalesce(encode(sha256(convert_to(
    nullif(current_setting('request.headers', true), '')::jsonb ->> 'x-trace-key',
    'UTF8')), 'hex') = '__TRACE_SHA256__', false)
$$;
REVOKE ALL ON FUNCTION secure_rag.trace_authorized() FROM PUBLIC, anon, authenticated;

CREATE OR REPLACE FUNCTION public.trace_demo_search(query_vector text, search_terms text)
RETURNS TABLE (source text, part integer, body text, dense_rank bigint, lexical_rank bigint, score double precision)
LANGUAGE plpgsql STABLE SECURITY DEFINER SET search_path = pg_catalog, extensions, pg_temp AS $$
BEGIN
    IF NOT secure_rag.trace_authorized() THEN
        RAISE insufficient_privilege;
    END IF;
    IF length(query_vector) > 40000 OR length(search_terms) > 3000 THEN
        RAISE invalid_parameter_value;
    END IF;
    RETURN QUERY
    WITH demo AS (
        SELECT d.source, d.part, d.body, d.embedding, d.terms
        FROM secure_rag.incident_chunks d
        WHERE d.collection = 'demo' AND d.part = 0
          AND d.source IN ('INC-1042', 'INC-2081', 'MAIL-47', 'OBS-72')
    ), dense AS (
        SELECT d.source, row_number() OVER
          (ORDER BY d.embedding <=> query_vector::extensions.vector(1024), d.source) AS pos
        FROM demo d ORDER BY pos LIMIT 24
    ), lexical AS (
        SELECT d.source, row_number() OVER
          (ORDER BY ts_rank_cd(d.terms, q) DESC, d.source) AS pos
        FROM demo d, websearch_to_tsquery('simple', search_terms) q
        WHERE d.terms @@ q ORDER BY pos LIMIT 24
    )
    SELECT d.source, d.part, d.body, a.pos, b.pos,
           (1.0 / (60 + a.pos) + coalesce(1.0 / (60 + b.pos), 0))::double precision AS fused
    FROM demo d JOIN dense a ON a.source=d.source LEFT JOIN lexical b ON b.source=d.source
    ORDER BY fused DESC, d.source LIMIT 8;
END
$$;

CREATE OR REPLACE FUNCTION public.trace_demo_metrics()
RETURNS jsonb LANGUAGE plpgsql STABLE SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
BEGIN
    IF NOT secure_rag.trace_authorized() THEN
        RAISE insufficient_privilege;
    END IF;
    RETURN (SELECT jsonb_build_object('id', r.id, 'recorded_at', r.recorded_at,
        'chunk_count', r.chunk_count, 'health_metrics', r.health_metrics,
        'detector_metrics', r.detector_metrics)
        FROM secure_rag.health_runs r ORDER BY r.id DESC LIMIT 1);
END
$$;
REVOKE ALL ON FUNCTION public.trace_demo_search(text,text), public.trace_demo_metrics()
    FROM PUBLIC, anon, authenticated;
GRANT EXECUTE ON FUNCTION public.trace_demo_search(text,text), public.trace_demo_metrics() TO anon;
NOTIFY pgrst, 'reload schema';
