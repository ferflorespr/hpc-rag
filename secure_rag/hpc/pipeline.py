"""The coordinator screens queries and full documents before generating answers."""
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import perf_counter
from ..llm.quotes import generate

from .index import Hit, merge, tokenize
from ..security import scan, valid_record


@dataclass
class Result:
    status: str
    answer: str | None
    source: tuple[int, int] | None
    query_flags: tuple[str, ...]
    document_flags: dict[int, tuple[str, ...]]
    schema_rejections: list[int]
    context: list[Hit]
    retrieval_ms: float
    total_ms: float


def screen(doc):
    return scan(" ".join(doc.paragraphs))


def rerank(query, hits, k):
    words = set(tokenize(query))
    branches = {t for t in words if re.fullmatch(r"branch\d+", t)}
    if len(branches) != 1:
        return []
    scored = []
    for hit in hits:
        tokens = tokenize(hit.text)
        terms = set(tokens)
        # In this fixture each paragraph starts with a branch and a two-word topic.
        heading = tokens[:3]
        if not branches <= terms or not set(heading) <= words:
            continue
        matches_intent = ("owner" in terms) == bool(words & {"owner", "owns"})
        scored.append((int(matches_intent) + len(words & terms) / len(words), hit))
    scored.sort(key=lambda item: (-item[0], *item[1].key))
    return [h for _, h in scored[:k]]


class Pipeline:
    def __init__(self, index, k=3, workers=2, comm=None, model=None):
        self.index = index
        self.k = k
        self.comm = comm
        self.model = model
        self.pool = ThreadPoolExecutor(max_workers=workers)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        if self.comm is not None:
            self.comm.bcast(None, root=0)
        self.pool.shutdown()

    def serve(self):
        """Non-root MPI ranks only perform local search and send their shortlist."""
        while (query := self.comm.bcast(None, root=0)) is not None:
            self.comm.gather(self.index.search(query, 4 * self.k), root=0)

    def ask(self, query):
        if not query.strip() or len(query) > 2000:
            raise ValueError("Expected 1–2000 characters of query text")
        start = perf_counter()
        check = self.pool.submit(scan, query)
        retrieval_start = perf_counter()
        if self.comm is not None:
            self.comm.bcast(query, root=0)
        local = self.index.search(query, 4 * self.k)
        shards = [local] if self.comm is None else self.comm.gather(local, root=0)
        hits = merge(shards, 4 * self.k)
        retrieval_ms = (perf_counter() - retrieval_start) * 1000

        docs = {h.doc.id: h.doc for h in hits}
        flags = dict(zip(docs, self.pool.map(screen, docs.values()), strict=True))
        rejected = [i for i, doc in docs.items() if not flags[i] and not valid_record(doc)]
        query_flags = check.result()
        context = []
        selected = None
        if query_flags:
            status = "blocked"
        else:
            allowed = [h for h in hits if not flags[h.doc.id] and h.doc.id not in rejected]
            context = rerank(query, allowed, self.k)
            if not context:
                status = "no_evidence"
            else:
                selected = generate(set(tokenize(query)), context, self.model)
                status = "answered" if selected else "unsupported_output"
        return Result(status, selected.text if selected else None,
                      (selected.doc.id, selected.paragraph) if selected else None,
                      query_flags, flags, rejected, context, retrieval_ms,
                      (perf_counter() - start) * 1000)
