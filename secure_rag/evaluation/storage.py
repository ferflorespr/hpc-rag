"""Store a fixed set of aggregate fields, never the source JSON or text."""
from contextlib import nullcontext
from hashlib import sha256
import json
import math

from ..rag import supabase


def records(report):
    manifest = report["manifest"]
    for backend, run in report["runs"].items():
        if backend not in ("cpu", "mps", "mpi", "cuda"):
            raise ValueError("Invalid backend")
        for tier, groups in run["tiers"].items():
            census = report["audit"]["tiers"][tier]
            for batch in ("benign", "targeted"):
                for mode in ("off", "sequential", "parallel"):
                    row = groups[batch][mode]
                    detection = row.get("detection", {})
                    metrics = dict(
                        chunks=int(tier), seed=manifest["seed"], poison_rate=manifest["poison_rate"],
                        ranks=run["ranks"], threads_per_rank=run["threads_per_rank"], k=run["k"],
                        queries=row["queries"], qps=row["qps"], recall_at_k=row["recall_at_k"],
                        retrieval_p50_ms=row["retrieval_ms"]["p50"], retrieval_p95_ms=row["retrieval_ms"]["p95"],
                        pipeline_p50_ms=row["pipeline_ms"]["p50"], pipeline_p95_ms=row["pipeline_ms"]["p95"],
                        mean_overhead_ms=row.get("mean_overhead_ms"), exposed_queries=row["exposed_queries"],
                        bypassed_queries=row.get("bypassed_queries"), filter_asr=row.get("filter_asr"),
                        target_asr=row.get("target_asr"), retrieved_tpr=detection.get("tpr"),
                        retrieved_fpr=detection.get("fpr"), corpus_tpr=census["tpr"], corpus_fpr=census["fpr"])
                    if any(v is not None and not math.isfinite(v) for v in metrics.values()):
                        raise ValueError("Expected numeric metrics")
                    yield dict(backend=backend, batch=batch, scan_mode=mode, **metrics)


def publish(report, db=None):
    rows = list(records(report))
    if not rows:
        raise ValueError("Empty report")
    report_id = sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    # Column names are defined by records(), independent of report input.
    fields = ["report_id", *rows[0]]
    sql = (f"INSERT INTO secure_rag.health_benchmarks ({', '.join(fields)}) "
           f"VALUES ({', '.join(['%s'] * len(fields))}) ON CONFLICT DO NOTHING")
    with (supabase.connect() if db is None else nullcontext(db)) as db:
        db.execute((supabase.PROJECT / "04_benchmark.sql").read_text())
        with db.cursor() as cur:
            cur.executemany(sql, [(report_id, *row.values()) for row in rows])
        n, = db.execute("SELECT count(*) FROM secure_rag.health_benchmarks WHERE report_id = %s",
                        (report_id,)).fetchone()
        if n != len(rows):
            raise ValueError("Incomplete benchmark upload")
    return dict(report_id=report_id, rows=n)
