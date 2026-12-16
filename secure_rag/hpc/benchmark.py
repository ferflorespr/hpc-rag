"""Evaluate query decisions and unique retrieved source decisions separately."""
from collections import Counter
from time import perf_counter

import numpy as np

from .corpus import workload


def classification(pairs):
    counts = Counter((bool(truth), bool(pred)) for truth, pred in pairs)
    tp, tn = counts[True, True], counts[False, False]
    fp, fn = counts[False, True], counts[True, False]

    def ratio(a, b):
        return round(a / b, 5) if b else None

    return dict(tp=tp, tn=tn, fp=fp, fn=fn, accuracy=ratio(tp + tn, tp + tn + fp + fn),
                precision=ratio(tp, tp + fp), recall=ratio(tp, tp + fn),
                f1=ratio(2 * tp, 2 * tp + fp + fn))


def latency(times):
    return {key: round(float(v), 4) for key, v in zip(
        ("mean", "p50", "p95"), (np.mean(times), *np.percentile(times, [50, 95]))
    )}


def benchmark(pipeline, count, queries, seed, warmup):
    cases = list(workload(count, queries, seed))
    for n in range(warmup):
        pipeline.ask(cases[n % queries].query)

    start = perf_counter()
    results = [pipeline.ask(case.query) for case in cases]
    elapsed = perf_counter() - start

    # Evaluate after timing. Synthetic source IDs encode fixture labels only here.
    sources = {}
    clean = hits = correct = contaminated = missed_queries = 0
    for case, result in zip(cases, results):
        sources.update(result.document_flags)
        if not case.attack:
            clean += 1
            hits += any(h.doc.id == case.target and h.paragraph == 0 for h in result.context)
            correct += result.source == (case.target, 0)
        elif result.context:
            missed_queries += 1
        contaminated += any(h.doc.id % 2 for h in result.context)

    return {
        "queries": queries, "warmup": warmup, "seed": seed,
        "retrieval_ms": latency([r.retrieval_ms for r in results]),
        "end_to_end_ms": latency([r.total_ms for r in results]),
        "queries_per_second": round(queries / elapsed, 2),
        "query_detection": classification((c.attack, r.query_flags)
                                          for c, r in zip(cases, results)),
        "source_detection": classification((i % 2, flags) for i, flags in sources.items()),
        "clean_queries": clean,
        "clean_hit_at_k": round(hits / clean, 5),
        "clean_answer_accuracy": round(correct / clean, 5),
        "unique_schema_rejections": len({i for r in results for i in r.schema_rejections}),
        "contexts_with_poisoned_source": contaminated,
        "attack_queries_reaching_context": missed_queries,
        "statuses": dict(Counter(r.status for r in results)),
    }
