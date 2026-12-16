"""Shared incident query path. Optional trace data contains no raw rejected content."""
from concurrent.futures import ThreadPoolExecutor
import re
from time import perf_counter

from ..llm import ollama
from ..security import scan
from .postgres import SEARCH


def elapsed(start):
    return round((perf_counter() - start) * 1000, 2)


def retrieve(db, group, question, *, trace=None, progress=None, search=None, models=ollama):
    start = perf_counter()
    vector, = models.embed([question])
    if trace is not None:
        trace["embedding_ms"] = elapsed(start)
    if progress:
        progress("Searching vectors and text")
    start = perf_counter()
    tokens = re.findall(r"[\w]+(?:[.@:-][\w]+)*", question.lower())
    params = {"vec": vector, "group": group, "words": " OR ".join(tokens)}
    rows = search(params) if search else db.execute(SEARCH, params).fetchall()
    if trace is not None:
        trace["search_ms"] = elapsed(start)
    return rows


def ask(db, group, question, *, trace=None, progress=None, search=None, models=ollama):
    if not question.strip() or len(question) > 800 or "\0" in question:
        raise ValueError("Expected 1 to 800 characters")
    if trace is not None:
        trace.clear()
    if progress:
        progress("Embedding and screening the question")
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=1) as workers:
        check = workers.submit(scan, question)
        hits = retrieve(db, group, question, trace=trace, progress=progress, search=search, models=models)
        flags = check.result()
    screen_start = perf_counter()
    if trace is not None:
        trace.update(retrieved=len(hits), candidates=[], excluded=0)
    if flags:
        if trace is not None:
            trace.update(screen_ms=elapsed(screen_start), total_ms=elapsed(start))
        return {"status": "blocked", "query_flags": flags}

    safe = []
    required = ollama.identifiers(question)
    for row in hits:
        source, part, body = row[:3]
        record = source + " " + body
        if scan(record):
            if trace is not None:
                trace["excluded"] += 1
            continue
        reason = "Eligible"
        if required and not required & ollama.identifiers(record):
            reason = "ID mismatch"
        elif len(safe) >= 5:
            reason = "Outside top 5"
        else:
            safe.append((source, part, body))
        if trace is not None:
            dense, lexical, score = row[3:]
            trace["candidates"].append(dict(source=source, chunk=part, dense=dense,
                                            lexical=lexical, score=score, decision=reason))
    if trace is not None:
        trace["screen_ms"] = elapsed(screen_start)
    retrieval_ms = elapsed(start)
    rerank = bool(safe) and not (len(safe) == 1 and required)
    if progress and rerank:
        progress("Reranking screened passages")
    stage = perf_counter()
    ranked = models.rerank(question, safe) if safe else []
    rerank_ms = elapsed(stage) if rerank else 0.0
    generate = bool(ranked) and not (len(ranked) == 1 and required)
    if progress and generate:
        progress("Generating and validating the answer")
    stage = perf_counter()
    result = models.answer(question, ranked) if ranked else None
    answer_ms = elapsed(stage) if ranked else None
    status = "answered" if result else "unsupported_output" if ranked else "no_evidence"
    total_ms = elapsed(start)
    if trace is not None:
        trace.update(rerank_ms=rerank_ms if rerank else None, answer_ms=answer_ms,
                     total_ms=total_ms, generated=generate, ranked=len(ranked), eligible=len(safe))
        positions = {(r[0], r[1]): i for i, r in enumerate(ranked, 1)}
        cited = {(r["source"], r["chunk"]) for r in (result or {}).get("citations", [])}
        for item in trace["candidates"]:
            key = item["source"], item["chunk"]
            item["rank"] = positions.get(key)
            if key in cited:
                item["decision"] = "Cited"
            elif key in positions:
                item["decision"] = "In context"
            elif item["decision"] == "Eligible":
                item["decision"] = "Not selected"
    return {"status": status, **(result or {}), "retrieval_ms": retrieval_ms,
            "rerank_ms": rerank_ms, "total_ms": total_ms}
