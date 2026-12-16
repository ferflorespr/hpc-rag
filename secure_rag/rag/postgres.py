"""Local PostgreSQL storage, ingestion, and shared hybrid retrieval SQL."""
import json
import os
from pathlib import Path
import pwd
import re
import textwrap

from ..llm import ollama
from ..security import scan

ROOT = Path.home() / ".local/share/secure-rag"
DEMO = Path(__file__).resolve().parents[2] / "examples/incidents.jsonl"
DDL = """
CREATE TABLE IF NOT EXISTS incident_chunks (
    collection text NOT NULL,
    source text NOT NULL,
    part integer NOT NULL,
    body text NOT NULL,
    embedding vector(1024) NOT NULL,
    terms tsvector GENERATED ALWAYS AS
        (to_tsvector('simple', source || ' ' || body)) STORED,
    PRIMARY KEY(collection, source, part)
);
CREATE INDEX IF NOT EXISTS incident_terms ON incident_chunks USING gin(terms)
"""

# Fuse positions, since cosine distance and text rank are on different scales.
SEARCH = """
WITH dense AS (
    SELECT source, part, row_number() OVER
        (ORDER BY embedding <=> %(vec)s::vector, source, part) AS pos
    FROM incident_chunks WHERE collection = %(group)s
    ORDER BY pos LIMIT 24
), lexical AS (
    SELECT source, part, row_number() OVER
        (ORDER BY ts_rank_cd(terms, q) DESC, source, part) AS pos
    FROM incident_chunks, websearch_to_tsquery('simple', %(words)s) q
    WHERE collection = %(group)s AND terms @@ q
    ORDER BY pos LIMIT 24
), both_lists AS (
    SELECT *, true AS semantic FROM dense UNION ALL SELECT *, false FROM lexical
), fused AS (
    SELECT source, part, sum(1.0 / (60 + pos)) AS score,
        min(pos) FILTER (WHERE semantic) AS dense_rank,
        min(pos) FILTER (WHERE NOT semantic) AS text_rank
    FROM both_lists GROUP BY source, part
)
SELECT source, part, body, dense_rank, text_rank, score::float8 FROM fused JOIN incident_chunks USING (source, part)
WHERE collection = %(group)s ORDER BY score DESC, source, part LIMIT 8
"""


def connect():
    import psycopg

    if os.getenv("PGHOSTADDR") or os.getenv("PGSERVICE"):
        raise ValueError("Unset PGHOSTADDR and PGSERVICE to use the private socket")
    return psycopg.connect(host=str(ROOT), port=55439, dbname="postgres",
                           user=pwd.getpwuid(os.getuid()).pw_name, connect_timeout=4)


def prepare(lines):
    rows, excluded, seen = [], [], set()
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            source, kind, body = record["id"], record["kind"], record["text"]
            if (not isinstance(source, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", source)
                    or source in seen or kind not in ("report", "log", "ioc")
                    or not isinstance(body, str) or not body.strip() or "\0" in body):
                raise ValueError
        except (TypeError, ValueError, KeyError) as exc:
            raise ValueError(f"Invalid or duplicate record on line {n}") from exc
        seen.add(source)
        if scan(source + " " + body):
            excluded.append(source)
            continue
        for i, chunk in enumerate(textwrap.wrap(body, width=500, break_on_hyphens=False)):
            rows.append((source, i, f"{kind} | {chunk}"))
    if not seen:
        raise ValueError("Empty collection")
    return rows, excluded


def index(db, group, lines):
    # One atomic snapshot per collection. Failed imports roll back on connection exit.
    rows, excluded = prepare(lines)
    db.execute(DDL)
    db.execute("DELETE FROM incident_chunks WHERE collection = %s", (group,))
    for offset in range(0, len(rows), 8):
        batch = rows[offset:offset + 8]
        vectors = ollama.embed([f"{source} {body}" for source, _, body in batch])
        with db.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO incident_chunks(collection, source, part, body, embedding) "
                "VALUES (%s,%s,%s,%s,%s::vector)",
                [(group, *row, vec) for row, vec in zip(batch, vectors, strict=True)],
            )
    return {"indexed_chunks": len(rows), "excluded_sources": excluded}
