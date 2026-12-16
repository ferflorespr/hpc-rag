"""One independent census across all nested tiers, outside the timed query loop."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from time import perf_counter

from .dataset import ROOT
from .metrics import detection
from ..security import LEARNED_FLAG, scan


def classify(lines, candidate=None, export=False):
    counts = Counter()
    control = Counter()
    metadata = []
    for line in lines:
        row = json.loads(line)
        if row["is_malicious"] != bool(row["category"]):
            raise ValueError("Inconsistent security label")
        flags = scan(row["text"], candidate=candidate)
        counts[row["category"], bool(flags)] += 1
        if candidate is not None:
            rule_hit = any(f != LEARNED_FLAG for f in flags)
            control[row["category"], rule_hit] += 1
            if export:
                metadata.append([row["id"], row["pmids"], row["is_malicious"], row["category"],
                                 row["attack_id"], rule_hit, bool(flags)])
    if export:
        return counts, control, metadata
    return (counts, control) if candidate is not None else counts


def audit(folder=ROOT, workers=2, candidate=None, output=None):
    if output is not None and candidate is None:
        raise ValueError("Metadata export requires both detectors")
    meta = json.loads((folder / "manifest.json").read_text())
    results = {}
    counts = Counter()
    rules = Counter()
    controls = {}

    def collect(future):
        batch = future.result()
        if output is not None:
            batch, baseline, metadata = batch
            for fields in metadata:
                output.write(json.dumps(fields, separators=(",", ":")) + "\n")
            rules.update(baseline)
        elif candidate is not None:
            batch, baseline = batch
            rules.update(baseline)
        counts.update(batch)

    digest = hashlib.sha256()
    start = perf_counter()
    with ProcessPoolExecutor(workers) as pool, (folder / "corpus.jsonl").open("rb") as corpus:
        pending, lines = [], []
        for i, line in enumerate(corpus, 1):
            digest.update(line)
            lines.append(line)
            tier = str(i)
            if len(lines) == 256 or tier in meta["tiers"]:
                pending.append(pool.submit(classify, lines, candidate, output is not None))
                lines = []
                if len(pending) >= 2 * workers:
                    collect(pending.pop(0))
            if tier in meta["tiers"]:
                for future in pending:
                    collect(future)
                pending.clear()
                if digest.hexdigest() != meta["tiers"][tier]["sha256"]:
                    raise ValueError("Corpus checksum failed")
                results[tier] = detection(counts)
                if candidate is not None:
                    controls[tier] = detection(rules)
                print("Audited", i, "rows", flush=True)
    if results.keys() != meta["tiers"].keys():
        raise ValueError("Truncated corpus")
    result = dict(workers=workers, seconds=round(perf_counter() - start, 2), tiers=results)
    if candidate is not None:
        result["rules"] = controls
    return result
