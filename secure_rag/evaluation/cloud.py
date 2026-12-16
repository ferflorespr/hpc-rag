"""Publish the healthcare dashboard and strictly typed chunk metadata together."""
import hashlib
import json
import math
import re
from pathlib import Path

from ..rag import supabase
from .storage import publish

ROOT = Path(__file__).resolve().parents[2] / "build" / "health"
CATEGORIES = {"BIPIA", "SafeRAG/ICC", "SafeRAG/SA", "SafeRAG/SN", "SafeRAG/WDoS"}
KEYS = CATEGORIES | set("""
10000 100000 500000 accuracy benign by_category bypassed_queries combined cpu cuda
detected detection dev_attacks dev_clean_articles dev_controls dev_detected dev_false_positives
device exposed_queries f1 features filter_asr fn fp fpr k mean mean_overhead_ms mpi mps
n off p50 p95 parallel pipeline_ms precision qps queries ranks recall_at_k retrieval_ms
retrieved_targets rules scan_ms seconds sequential span target_asr targeted threads_per_rank
threshold tiers tn tp tpr train_attacks train_clean_articles warmup workers
audit runs retrieval development manifest seed poison_rate width stride malicious bytes
""".split())


def metrics(data):
    """Project onto known metric names. Text fields and arbitrary labels stay local."""
    if not isinstance(data, dict):
        if data is None or type(data) in (int, float) and math.isfinite(data):
            return data
        raise ValueError("Expected finite numerical measurements")
    result = {}
    for key, value in data.items():
        if key == "device" and value in ("cpu", "cuda", "mps"):
            result[key] = value
        elif key.endswith("sha256") and key in ("sha256", "training_sha256", "ranking_sha256",
                                                "decisions_sha256"):
            if not re.fullmatch("[0-9a-f]{64}", value):
                raise ValueError("Invalid digest")
            result[key] = value
        elif key in KEYS:
            result[key] = metrics(value)
    return result


def validate(fields, index, references):
    ident, pmids, label, category, attack, rules, combined = fields
    if (type(ident) is not int or ident != index or not isinstance(pmids, list) or not pmids
            or not all(type(p) is int and 0 < p < 2**31 for p in pmids)
            or not all(type(x) is bool for x in (label, rules, combined))
            or (rules and not combined)
            or (label and (category, attack) not in references)
            or (not label and (category is not None or attack is not None))):
        raise ValueError(f"Invalid metadata at chunk {index}")


def detector_rows(report):
    for tier, batches in report["retrieval"]["tiers"].items():
        for batch in ("benign", "targeted"):
            for name in ("rules", "combined"):
                for mode in ("sequential", "parallel"):
                    r = batches[batch][name][mode]
                    d = r["detection"]
                    yield (int(tier), batch, name, mode, r["queries"], r["exposed_queries"],
                           r["bypassed_queries"], r["filter_asr"], d["tpr"], d["fpr"], d["f1"],
                           r["scan_ms"]["mean"], r["mean_overhead_ms"], r["pipeline_ms"]["p95"],
                           r["qps"])


def copy_metadata(db, run_id, expected, digest, path, references):
    checksum = hashlib.sha256()
    count = 0
    with path.open("rb") as f, db.cursor() as cur:
        with cur.copy("""COPY secure_rag.health_chunks
                (run_id,chunk_id,pmids,is_malicious,category,attack_id,rules_flagged,combined_flagged)
                FROM STDIN""") as stream:
            for line in f:
                fields = json.loads(line)
                validate(fields, count, references)
                checksum.update(line)
                stream.write_row((run_id, *fields))
                count += 1
                if count % 100000 == 0:
                    print("Transferred", count, "metadata rows", flush=True)
    if count != expected or checksum.hexdigest() != digest:
        raise ValueError("Metadata changed during transfer")


def verify(db, run_id, detector, benchmark_id, expected):
    counts = db.execute("""SELECT count(*), count(*) FILTER (WHERE is_malicious),
        count(*) FILTER (WHERE rules_flagged), count(*) FILTER (WHERE combined_flagged AND is_malicious),
        count(*) FILTER (WHERE combined_flagged AND NOT is_malicious), min(chunk_id), max(chunk_id)
        FROM secure_rag.health_chunks WHERE run_id = %s""", (run_id,)).fetchone()
    n = max(map(int, detector["audit"]["tiers"]))
    combined = detector["audit"]["tiers"][str(n)]
    rules = detector["audit"]["rules"][str(n)]
    if counts != (n, combined["tp"] + combined["fn"], rules["tp"] + rules["fp"],
                  combined["tp"], combined["fp"], 0, n - 1):
        raise ValueError("Stored chunk census differs from detector audit")
    measured, = db.execute("SELECT count(*) FROM secure_rag.detector_benchmarks WHERE run_id=%s",
                           (run_id,)).fetchone()
    original, = db.execute("SELECT count(*) FROM secure_rag.health_benchmarks WHERE report_id=%s",
                           (benchmark_id,)).fetchone()
    if measured != len(list(detector_rows(detector))) or original != expected:
        raise ValueError("Stored benchmark count mismatch")
    return dict(run_id=run_id, health_chunks=n, insertions=counts[1], rules_flagged=counts[2],
                true_positives=counts[3], false_positives=counts[4],
                detector_benchmarks=measured, health_benchmarks=original)


def load(db):
    row = db.execute("""SELECT id, recorded_at, chunk_count, health_metrics, detector_metrics
                        FROM secure_rag.health_runs ORDER BY id DESC LIMIT 1""").fetchone()
    if not row:
        raise ValueError("No Supabase snapshot available")
    return row


def sync(health, detector, digest, path=ROOT / "chunk_metadata.jsonl"):
    from psycopg.types.json import Jsonb
    from .dataset import attacks
    from .sources import DATA, verify as verify_file

    if health["manifest"] != detector["manifest"]:
        raise ValueError("Reports use different corpora")
    for name in ("nctd.json", "text_attack_test.json"):
        verify_file(DATA / name, name)
    references = {(category, key) for category, rows in attacks().items() for key, _ in rows}
    clean, paired = metrics(health), metrics(detector)
    n = max(map(int, paired["audit"]["tiers"]))
    signature = hashlib.sha256(json.dumps([digest, clean, paired], sort_keys=True).encode()).hexdigest()
    with supabase.connect() as db:
        db.execute("SET LOCAL statement_timeout = '5min'")
        before = db.execute("""SELECT tablename FROM pg_tables
                             WHERE schemaname='secure_rag' ORDER BY tablename""").fetchall()
        print("Existing secure_rag tables:", [r[0] for r in before], flush=True)
        if ("incident_chunks",) not in before:
            supabase.initialize(db)
        baseline = publish(health, db=db)
        db.execute((supabase.PROJECT / "06_healthcare.sql").read_text())
        created = db.execute("""INSERT INTO secure_rag.health_runs
            (snapshot_sha256, metadata_sha256, benchmark_id, chunk_count, health_metrics, detector_metrics)
            VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT (snapshot_sha256) DO NOTHING RETURNING id""",
            (signature, digest, baseline["report_id"], n, Jsonb(clean), Jsonb(paired))).fetchone()
        if created:
            run_id, = created
            with db.cursor() as cur:
                cur.executemany("""INSERT INTO secure_rag.detector_benchmarks
                    (run_id,chunks,batch,detector,scan_mode,queries,exposed_queries,bypassed_queries,
                    filter_asr,retrieved_tpr,retrieved_fpr,retrieved_f1,mean_scan_ms,mean_overhead_ms,
                    pipeline_p95_ms,qps) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                    [(run_id, *row) for row in detector_rows(paired)])
            copy_metadata(db, run_id, n, digest, path, references)
        else:
            run_id, = db.execute("SELECT id FROM secure_rag.health_runs WHERE snapshot_sha256=%s",
                                 (signature,)).fetchone()
        verify(db, run_id, paired, baseline["report_id"], baseline["rows"])
    # Reconnect after commit, avoiding verification against uncommitted writes.
    with supabase.connect() as db:
        supabase.read_only(db)
        result = verify(db, run_id, paired, baseline["report_id"], baseline["rows"])
        stored = db.execute("SELECT health_metrics,detector_metrics FROM secure_rag.health_runs WHERE id=%s",
                            (run_id,)).fetchone()
        if stored != (clean, paired):
            raise ValueError("Stored report mismatch")
        result.update(incident_chunks=supabase.check(db)["rows"], schema="secure_rag",
                      database_bytes=db.execute("SELECT pg_database_size(current_database())").fetchone()[0])
        return result
