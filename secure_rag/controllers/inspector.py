"""Read-only demo queries and recorded runs for interactive clients."""
import json
from pathlib import Path

from ..rag import pipeline, postgres, space, supabase
from ..llm import ollama

RESULTS = Path(__file__).resolve().parents[2] / "results"


def has_database_password():
    return bool(supabase.database_password())


def inspect(question, backend="Local PostgreSQL", password="", progress=None):
    if space.hosted():
        trace = {}
        result = space.ask(question, trace, progress)
        return {"question": question, "backend": "Hugging Face · Supabase",
                "embedding": ollama.EMBED, "model": ollama.QWEN, "trace": trace, **result}
    if backend == "Supabase":
        db = supabase.connect(password)
    elif backend == "Local PostgreSQL":
        db = postgres.connect()
    else:
        raise ValueError("Unknown database")
    trace = {}
    with db:
        if backend == "Supabase":
            supabase.read_only(db)
        else:
            db.execute("SET TRANSACTION READ ONLY")
        result = pipeline.ask(db, "demo", question, trace=trace, progress=progress)
    return {"question": question, "backend": backend, "embedding": ollama.EMBED,
            "model": ollama.QWEN, "trace": trace, **result}


def examples():
    return json.loads((RESULTS / "traces.json").read_text())


def benchmarks():
    return json.loads((RESULTS / "comparison.json").read_text())["runs"]


def healthcare():
    return json.loads((RESULTS / "health.json").read_text())


def detectors():
    path = RESULTS / "detectors.json"
    return json.loads(path.read_text()) if path.is_file() else None


def cloud_healthcare():
    if space.hosted():
        return space.healthcare()
    from ..evaluation.cloud import load
    with supabase.connect() as db:
        supabase.read_only(db)
        return load(db)
