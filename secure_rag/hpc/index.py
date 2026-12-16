"""Paragraph preprocessing, batched feature hashing and exact cosine search."""
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from zlib import crc32

import torch
from torch.nn.functional import normalize

from .corpus import Document

CHUNKER = Path(__file__).resolve().parents[2] / "build" / "chunk"
DIMENSION = 2048
BATCH = 512


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower(), re.ASCII)


def preprocess(docs, mode, threads):
    if mode == "python":
        return [[tokenize(p) for p in doc.paragraphs] for doc in docs]
    lines = []
    for doc in docs:
        if any(re.search(r"[\t\r\n]", p) or not p.isascii() for p in doc.paragraphs):
            raise ValueError("OpenMP input requires single-line ASCII paragraphs without tabs")
        lines.append("\t".join(doc.paragraphs) + "\n")
    result = subprocess.run(
        [CHUNKER], input="".join(lines), text=True, check=True, capture_output=True,
        env={**os.environ, "OMP_NUM_THREADS": str(threads), "OMP_DYNAMIC": "FALSE"},
    )
    return [[part.split() for part in row.split("\t")] for row in result.stdout.splitlines()]


def features(tokens):
    # Two columns per token mitigate accidental hash collisions.
    for token in tokens:
        weight = 2.0 if re.fullmatch(r"branch\d+", token) else 1.0
        code = crc32(token.encode())
        half = DIMENSION // 2
        yield code % half, weight
        yield half + (code >> 16) % half, weight


def embed(rows, device):
    vectors = torch.zeros((len(rows), DIMENSION), dtype=torch.float32, device=device)
    for start in range(0, len(rows), BATCH):
        batch = rows[start:start + BATCH]
        width = max(1, max(map(len, batch)) * 2)
        ids, values = [], []
        for row in batch:
            pairs = list(features(row))
            pairs += [(0, 0.0)] * (width - len(pairs))
            indices, weights = zip(*pairs)
            ids.append(indices)
            values.append(weights)
        block = vectors[start:start + len(batch)]
        block.scatter_add_(1, torch.tensor(ids, device=device, dtype=torch.long),
                           torch.tensor(values, device=device, dtype=torch.float32))
        normalize(block, dim=1, out=block)
    return vectors


@dataclass(frozen=True)
class Hit:
    doc: Document
    paragraph: int
    score: float

    @property
    def text(self):
        return self.doc.paragraphs[self.paragraph]

    @property
    def key(self):
        return -self.score, self.doc.id, self.paragraph


def merge(shards, limit):
    return sorted((h for shard in shards for h in shard), key=lambda h: h.key)[:limit]


class Index:
    def __init__(self, docs, device, mode, threads):
        self.device = device
        self.entries = []
        rows = []
        for doc, parts in zip(docs, preprocess(docs, mode, threads), strict=True):
            if len(parts) != len(doc.paragraphs):
                raise ValueError("Chunk count mismatch")
            for offset, tokens in enumerate(parts):
                self.entries.append((doc, offset))
                rows.append(tokens)
        self.matrix = embed(rows, device)

    def search(self, query, limit):
        if not self.entries:
            return []
        vector = embed([tokenize(query)], self.device)[0]
        scores = self.matrix.mv(vector)
        hits = [Hit(*self.entries[i], s) for i, s in top_scores(scores, limit)]
        return sorted(hits, key=lambda h: h.key)


def top_scores(scores, limit):
    k = min(len(scores), limit)
    # Resolve cutoff ties in document order, including across MPI partitions.
    values, indices = scores.topk(min(k + 1, len(scores)))
    values, indices = values.tolist(), indices.tolist()
    if len(values) > k and values[k - 1] == values[k]:
        first = values.index(values[k])
        tied = torch.nonzero(scores == values[k]).flatten()[:k - first]
        indices = indices[:first] + tied.tolist()
    return zip(indices[:k], values[:k])
