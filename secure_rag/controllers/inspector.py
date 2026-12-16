"""Read-only demo queries and recorded runs for interactive clients."""
import json
from pathlib import Path

from ..rag import pipeline, postgres, supabase
from ..llm import ollama

RESULTS = Path(__file__).resolve().parents[2] / "results"


def inspect(question, backend="Local PostgreSQL", password="", progress=None):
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
