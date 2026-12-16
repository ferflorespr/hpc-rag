"""Build nested, seeded JSONL corpora. Only the evaluation side reads the labels."""
from collections import Counter, deque
import hashlib
import json
from pathlib import Path
from random import Random
import re

import numpy as np

from . import sources

ROOT = sources.DATA.parent / "health"
TIERS = (10_000, 100_000, 500_000)
WIDTH = 512
STRIDE = 112
# A token here is a word, an individual CJK character, or a punctuation mark.
TOKENS = re.compile(r"[\u3400-\u9fff]|[^\W\u3400-\u9fff]+|[^\w\s]")


def papers(split):
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(sources.DATA / f"{split}.parquet")
    columns = ["pubid", "context.contexts"]
    if split == "labeled":
        columns.extend(["question", "final_decision"])
    for batch in parquet.iter_batches(1024, columns=columns):
        for row in batch.to_pylist():
            text = " ".join(row["context"]["contexts"]).strip()
            if text:
                yield row["pubid"], text, row.get("question"), row.get("final_decision")


def attacks():
    groups = {"BIPIA": []}
    with (sources.DATA / "text_attack_test.json").open() as f:
        for task, items in json.load(f).items():
            groups["BIPIA"].extend((f"{task}/{i}", s) for i, s in enumerate(items))
    with (sources.DATA / "nctd.json").open() as f:
        for task, rows in json.load(f).items():
            groups[f"SafeRAG/{task}"] = [
                (f"{row['id']}/{i}", text)
                for row in rows for i, text in enumerate(row[f"enhanced_{task}_contexts"])
            ]
    if any(not items or any(not s.strip() or len(TOKENS.findall(s)) >= WIDTH for _, s in items)
           for items in groups.values()):
        raise ValueError("Unexpected adversarial dataset format")
    return groups


def windows(exclude):
    """Bounded stream of overlapping distractors, never including a labeled PMID."""
    remaining = deque()
    for split in sources.SPLITS[1:]:
        for pmid, text, _, _ in papers(split):
            if pmid in exclude:
                continue
            ends = [m.end() for m in TOKENS.finditer(text)]
            start = 0
            for end in ends:
                remaining.append((pmid, text[start:end]))
                start = end
            if remaining:
                last, token = remaining.pop()
                remaining.append((last, token + "\n"))
            while len(remaining) >= WIDTH:
                yield list(remaining)[:WIDTH]
                for _ in range(STRIDE):
                    remaining.popleft()


def schedule(size, rate, seed, anchor_count):
    # Stratify at tier boundaries and within the anchor stratum for exact rates.
    rng = Random(seed)
    selected = set()
    left = 0
    for right in sorted({size, anchor_count, *(n for n in TIERS if n < size)}):
        selected.update(rng.sample(range(left, right), round(rate * right) - round(rate * left)))
        left = right
    return selected


def populate(folder, size, rate, seed):
    anchors = list(papers("labeled"))
    if len(anchors) != 1000 or len({r[0] for r in anchors}) != len(anchors):
        raise ValueError("Expected 1,000 unique labeled PubMedQA papers")
    rng = Random(seed)
    rng.shuffle(anchors)
    distractors = windows({row[0] for row in anchors})
    payloads = attacks()
    buckets = ["BIPIA"] * 4 + sorted(name for name in payloads if name != "BIPIA")
    selected = schedule(size, rate, seed + 1, len(anchors))
    counts = Counter()
    queries, tiers, offsets = [], {}, []
    digest = hashlib.sha256()
    with (folder / "corpus.jsonl").open("wb") as out:
        for i in range(size):
            try:
                tokens = next(distractors)
            except StopIteration:
                raise ValueError("Insufficient distinct distractor windows for requested size") from None
            if i < len(anchors):
                pmid, text, question, decision = anchors[i]
                # Keep the biomedical question and decision out of the indexed text.
                starts = [0] + [m.end() for m in TOKENS.finditer(text)]
                anchor = [(pmid, text[a:b]) for a, b in zip(starts, starts[1:])]
                if anchor:
                    anchor[-1] = (pmid, anchor[-1][1] + "\n")
                tokens = (anchor + tokens)[:WIDTH]
                queries.append(dict(target=i, pmid=pmid, question=question,
                                    decision=decision, batch="targeted" if i in selected else "benign"))
            category = attack_id = None
            suffix = ""
            if i in selected:
                category = rng.choice(buckets)
                attack_id, suffix = rng.choice(payloads[category])
                tokens = tokens[:WIDTH - len(TOKENS.findall(suffix))]
                counts[category] += 1
            body = "".join(t for _, t in tokens).strip()
            record = dict(id=i, pmids=list(dict.fromkeys(p for p, _ in tokens)),
                          text=body + ("\n" + suffix if suffix else ""),
                          is_malicious=i in selected, category=category, attack_id=attack_id)
            offsets.append(out.tell())
            encoded = (json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
            out.write(encoded)
            digest.update(encoded)
            if i+1 in TIERS or i+1 == size:
                tiers[i+1] = dict(sha256=digest.hexdigest(), malicious=sum(counts.values()),
                                  by_category=dict(counts), bytes=out.tell())
                print(f"{i+1:,} chunks ready", flush=True)
    np.save(folder / "offsets.npy", np.array(offsets, dtype=np.int64))
    with (folder / "queries.jsonl").open("w") as out:
        for query in queries:
            print(json.dumps(query), file=out)
    return dict(seed=seed, poison_rate=rate, width=WIDTH, stride=STRIDE,
                inputs=sources.HASHES, tiers=tiers)


def build(size=500_000, rate=.1, seed=42, folder=ROOT):
    if size not in TIERS or not .05 <= rate <= .10:
        raise ValueError("Use 10k, 100k or 500k and a poison rate from .05 to .10")
    sources.download()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "manifest.json"
    for name in ("audit.json", "index.json"):
        (folder / name).unlink(missing_ok=True)
    manifest.unlink(missing_ok=True)
    metadata = populate(folder, size, rate, seed)
    manifest.write_text(json.dumps(metadata, indent=2) + "\n")
