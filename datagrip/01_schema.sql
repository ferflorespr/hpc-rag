-- Run in a new Supabase project as postgres.
CREATE SCHEMA IF NOT EXISTS extensions;
CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA extensions;
CREATE SCHEMA IF NOT EXISTS secure_rag;
REVOKE ALL ON SCHEMA secure_rag FROM PUBLIC, anon, authenticated;

CREATE TABLE IF NOT EXISTS secure_rag.incident_chunks (
    collection text NOT NULL CHECK (collection = 'demo'),
    source text NOT NULL,
    part integer NOT NULL CHECK (part >= 0),
    body text NOT NULL,
    embedding extensions.vector(1024) NOT NULL,
    terms tsvector GENERATED ALWAYS AS
        (to_tsvector('simple', source || ' ' || body)) STORED,
    PRIMARY KEY (collection, source, part)
);
CREATE INDEX IF NOT EXISTS incident_terms ON secure_rag.incident_chunks USING gin(terms);
ALTER TABLE secure_rag.incident_chunks ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON secure_rag.incident_chunks FROM PUBLIC, anon, authenticated;
