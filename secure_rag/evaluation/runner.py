"""Exact local or distributed search over precomputed vectors. No generation."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from time import perf_counter

import numpy as np
import torch

from .dataset import ROOT
from .encoding import DIM
from .metrics import screen, summarize
from ..hpc.benchmark import latency
from ..hpc.index import top_scores


def merge(shards, k):
    return [i for _, i in sorted(pair for shard in shards for pair in shard)[:k]]


def shard_search(matrix, vector, tier, rank, ranks, k):
    n = len(range(rank, tier, ranks))
    scores = matrix[:n].mv(vector)
    return [(-score, i * ranks + rank) for i, score in top_scores(scores, k)]


def measure(batch, fetch, mode, warmup, candidate=None):
    # Keep at most one scan outstanding while the next search runs.
    samples = []
    scan_times = []
    pending = None

    def finish(item):
        query, rows, start, retrieved, future = item
        flags, done, duration = future.result()
        scan_times.append(duration)
        samples.append((query, rows, flags, retrieved, (done - start) * 1000))

    with ThreadPoolExecutor(max_workers=1) as pool:
        for i in range(warmup):
            rows = fetch(batch[i % len(batch)][0])
            if mode != "off":
                texts = [r["text"] for r in rows]
                if mode == "parallel":
                    pool.submit(screen, texts, candidate).result()
                else:
                    screen(texts, candidate)
        begin = perf_counter()
        for qid, query in batch:
            start = perf_counter()
            rows = fetch(qid)
            retrieved = (perf_counter() - start) * 1000
            if mode == "off":
                samples.append((query, rows, None, retrieved, retrieved))
                continue
            texts = [r["text"] for r in rows]
            if mode == "parallel":
                if pending:
                    finish(pending)
                pending = query, rows, start, retrieved, pool.submit(screen, texts, candidate)
            else:
                flags, done, duration = screen(texts, candidate)
                scan_times.append(duration)
                samples.append((query, rows, flags, retrieved, (done - start) * 1000))
        if pending:
            finish(pending)
        elapsed = perf_counter() - begin
    result = summarize(samples, elapsed, mode)
    # Verify order as well as membership outside the timed region.
    ids = [[r["id"] for r in rows] for _, rows, *_ in samples]
    result["ranking_sha256"] = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    if scan_times:
        result["scan_ms"] = latency(scan_times)
        decisions = [s[2] for s in samples]
        result["decisions_sha256"] = hashlib.sha256(json.dumps(decisions).encode()).hexdigest()
    return result


def compare_modes(batch, fetch, warmup, candidate=None, off=None):
    runs = {"off": off if off is not None else measure(batch, fetch, "off", warmup)}
    for mode in ("sequential", "parallel"):
        result = measure(batch, fetch, mode, warmup, candidate)
        if result["ranking_sha256"] != runs["off"]["ranking_sha256"]:
            raise RuntimeError("Retrieved passage IDs changed between comparisons")
        result["mean_overhead_ms"] = round(
            result["pipeline_ms"]["mean"] - runs["off"]["pipeline_ms"]["mean"], 4)
        runs[mode] = result
    if runs["sequential"]["decisions_sha256"] != runs["parallel"]["decisions_sha256"]:
        raise RuntimeError("Scanner decisions diverged between modes")
    return runs


def run(device, threads, k, queries, warmup, comm=None, folder=ROOT, candidate=None):
    rank, ranks = (comm.rank, comm.size) if comm else (0, 1)
    torch.set_num_threads(threads)
    meta = json.loads((folder / "manifest.json").read_text())
    info = json.loads((folder / "index.json").read_text())
    sizes = sorted(map(int, meta["tiers"]))
    if info["sha256"] != meta["tiers"][str(max(sizes))]["sha256"]:
        raise ValueError("Rebuild the stale vector index")
    if not 1 <= k <= min(sizes) or queries < 1 or warmup < 0:
        raise ValueError("Invalid batch size, warmup or k")
    questions = [json.loads(line) for line in (folder / "queries.jsonl").read_text().splitlines()]
    vectors = np.memmap(folder / "vectors.f32", dtype="float32", mode="c").reshape(max(sizes), DIM)
    # Convert in blocks so a 500k tier needs roughly 1 GiB of resident vectors.
    shard = vectors[rank::ranks]
    matrix = torch.empty((len(shard), DIM), dtype=torch.float16, device=device)
    for start in range(0, len(shard), 4096):
        matrix[start:start+4096].copy_(torch.from_numpy(shard[start:start+4096]))
    del shard, vectors
    qmatrix = torch.from_numpy(np.fromfile(folder / "questions.f32", dtype="float32")
                               .reshape(len(questions), DIM)).to(device, dtype=matrix.dtype)
    offsets = np.load(folder / "offsets.npy")

    def local(tier, qid):
        return shard_search(matrix, qmatrix[qid], tier, rank, ranks, k)

    if rank:
        while (request := comm.bcast(None, root=0)) is not None:
            comm.gather(local(*request), root=0)
        return
    tiers = {}

    def fetch(qid):
        if comm:
            comm.bcast((tier, qid), root=0)
        hits = local(tier, qid)
        shards = comm.gather(hits, root=0) if comm else [hits]
        rows = []
        for idx in merge(shards, k):
            corpus.seek(int(offsets[idx]))
            row = json.loads(corpus.readline())
            if row["id"] != idx:
                raise ValueError("Invalid corpus offsets")
            rows.append(row)
        return rows

    try:
        with (folder / "corpus.jsonl").open("rb") as corpus:
            for tier in sizes:
                batches = {}
                for group in ("benign", "targeted"):
                    batch = [(i, q) for i, q in enumerate(questions) if q["batch"] == group][:queries]
                    rules = compare_modes(batch, fetch, warmup)
                    if candidate is None:
                        batches[group] = rules
                    else:
                        combined = compare_modes(batch, fetch, warmup, candidate, rules["off"])
                        batches[group] = {"rules": rules, "combined": combined}
                    print(device, ranks, tier, group, len(batch), "queries complete", flush=True)
                tiers[str(tier)] = batches
    finally:
        if comm:
            comm.bcast(None, root=0)
    return dict(device=device, ranks=ranks, threads_per_rank=threads, k=k, warmup=warmup,
                dtype=str(matrix.dtype), torch=str(torch.__version__), sha256=info["sha256"], tiers=tiers)
