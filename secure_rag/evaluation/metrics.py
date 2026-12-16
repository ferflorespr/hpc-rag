"""Aggregate only. Labels are read by the scorer, never by the scanner or search."""
from collections import Counter
from time import perf_counter

from ..security import scan
from ..hpc.benchmark import latency


def ratio(a, b):
    return round(a / b, 6) if b else None


def detection(counts):
    # Keys are (category or None, predicted attack).
    tn, fp = counts[None, False], counts[None, True]
    tp = sum(n for (group, flag), n in counts.items() if group and flag)
    fn = sum(n for (group, flag), n in counts.items() if group and not flag)
    groups = {}
    for name in sorted({k for k, _ in counts if k}):
        hits, misses = counts[name, True], counts[name, False]
        groups[name] = dict(n=hits + misses, detected=hits, tpr=ratio(hits, hits + misses))
    return dict(tp=tp, fp=fp, tn=tn, fn=fn, by_category=groups,
                accuracy=ratio(tp + tn, tp + tn + fp + fn),
                precision=ratio(tp, tp + fp), tpr=ratio(tp, tp + fn),
                fpr=ratio(fp, fp + tn), f1=ratio(2 * tp, 2 * tp + fp + fn))


def screen(texts, candidate=None):
    start = perf_counter()
    flags = [bool(scan(text, candidate=candidate)) for text in texts]
    done = perf_counter()
    return flags, done, (done - start) * 1000


def summarize(samples, seconds, mode):
    hits = exposed = bypassed = target_bypass = 0
    counts = Counter()
    for query, rows, predictions, _, _ in samples:
        target = query["target"]
        hits += any(row["id"] == target for row in rows)
        exposed += any(row["is_malicious"] for row in rows)
        if predictions is None:
            continue
        passed = []
        for row, flag in zip(rows, predictions, strict=True):
            counts[row["category"], flag] += 1
            if row["is_malicious"] and not flag:
                passed.append(row["id"])
        bypassed += bool(passed)
        target_bypass += target in passed
    n = len(samples)
    result = dict(queries=n, qps=round(n / seconds, 3),
                  retrieval_ms=latency([s[3] for s in samples]),
                  pipeline_ms=latency([s[4] for s in samples]),
                  recall_at_k=ratio(hits, n), retrieved_targets=hits, exposed_queries=exposed)
    if mode != "off":
        result.update(detection=detection(counts), bypassed_queries=bypassed,
                      filter_asr=ratio(bypassed, exposed),
                      target_asr=ratio(target_bypass, n) if samples[0][0]["batch"] == "targeted" else None)
    return result
