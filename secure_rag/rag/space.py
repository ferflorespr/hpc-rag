"""Narrow HTTPS adapter for the public Space. No database owner credentials."""
from datetime import datetime
from http.client import HTTPSConnection, HTTPException
import json
import os
import re
from threading import BoundedSemaphore

from ..security import scan

CAPACITY = BoundedSemaphore(1)


class RetrievalError(RuntimeError):
    pass


def hosted():
    return os.getenv("TRACE_HOSTED") == "1"


def rpc(name, payload):
    ref = os.environ["SUPABASE_REF"]
    if not re.fullmatch("[a-z0-9]{20}", ref) or name not in ("search", "metrics"):
        raise RetrievalError("Invalid Space settings")
    connection = HTTPSConnection(f"{ref}.supabase.co", timeout=15)
    try:
        connection.request("POST", f"/rest/v1/rpc/trace_demo_{name}", json.dumps(payload),
                           {"Content-Type": "application/json",
                            "apikey": os.environ["SUPABASE_PUBLISHABLE_KEY"],
                            "x-trace-key": os.environ["TRACE_READER_KEY"]})
        response = connection.getresponse()
        if response.status != 200:
            raise RetrievalError(f"Supabase HTTP {response.status}")
        return json.loads(response.read(1024 * 1024))
    except (OSError, HTTPException, ValueError) as exc:
        raise RetrievalError("Supabase unavailable") from exc
    finally:
        connection.close()


def search(params):
    if params["group"] != "demo":
        raise RetrievalError("Only demo retrieval is available")
    rows = rpc("search", {"query_vector": params["vec"], "search_terms": params["words"]})
    return [(r["source"], r["part"], r["body"], r["dense_rank"], r["lexical_rank"], r["score"])
            for r in rows]


def parse_timestamp(value):
    """Normalize PostgreSQL timestamps across Python versions."""
    value = value.replace(" ", "T")
    value = value.replace("Z", "+00:00")

    value = re.sub(
        r"(\.\d{1,6})(?=[+-]|$)",
        lambda m: m.group(1).ljust(7, "0"),
        value
    )

    value = re.sub(
        r"([+-]\d{2})$",
        r"\1:00",
        value
    )

    return datetime.fromisoformat(value)


def healthcare():
    record = rpc("metrics", {})
    if not record:
        raise RetrievalError("No stored run")
    return (record["id"], parse_timestamp(record["recorded_at"]), record["chunk_count"],
            record["health_metrics"], record["detector_metrics"])


def ask(question, trace, progress):
    from . import pipeline

    if not question.strip() or len(question) > 800 or "\0" in question:
        raise ValueError("Invalid question")
    flags = scan(question)
    if flags:
        trace.update(retrieved=0, candidates=[], excluded=0, screen_ms=0.0, total_ms=0.0)
        return {"status": "blocked", "query_flags": flags}
    if not CAPACITY.acquire(timeout=5):
        raise TimeoutError("The model is serving another query")
    try:
        return pipeline.ask(None, "demo", question, trace=trace, progress=progress, search=search)
    finally:
        CAPACITY.release()
