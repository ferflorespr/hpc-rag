"""Command line interface for the synthetic enterprise RAG experiment."""
import argparse
import json
import os
import platform
import sys
from time import perf_counter

if __name__ == "__main__" and sys.argv[1:2] == ["local"]:
    # Keep the PyTorch runtime out of memory when Ollama owns inference.
    from secure_rag.local import main as local_main
    local_main(sys.argv[2:])
    sys.exit(0)

import torch

from secure_rag.benchmark import benchmark
from secure_rag.corpus import documents
from secure_rag.index import CHUNKER, Index
from secure_rag.pipeline import Pipeline


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return n


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, epilog="For Ollama and pgvector use python main.py local --help")
    parser.add_argument("action", choices=["ask", "benchmark"], nargs="?", default="ask")
    parser.add_argument("--query", default="What is the travel reimbursement policy at branch0000?")
    parser.add_argument("--policies", type=positive, default=4096)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--mpi", action="store_true", help="use mpi4py with mpiexec")
    parser.add_argument("--threads", type=positive, default=2, help="per rank")
    parser.add_argument("--preprocess", choices=["auto", "python", "openmp"], default="auto")
    parser.add_argument("--k", type=positive, default=3)
    parser.add_argument("--model", help="optional installed local Ollama model")
    parser.add_argument("--queries", type=positive, default=120)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.warmup < 0:
        parser.error("warmup must be nonnegative")
    if args.preprocess == "auto":
        args.preprocess = "openmp" if CHUNKER.is_file() else "python"
    if args.preprocess == "openmp" and not CHUNKER.is_file():
        parser.error("run 'make openmp' first")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("Apple MPS is unavailable in this PyTorch environment")
    if not args.mpi and any(int(os.environ.get(key, 1)) > 1
                            for key in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE")):
        parser.error("use --mpi with mpiexec")
    return args


def main():
    args = arguments()
    comm = None
    rank, size = 0, 1
    if args.mpi:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
        rank, size = comm.rank, comm.size
        if size < 2:
            raise SystemExit("Use mpiexec -n 2 or more ranks with --mpi")
    torch.set_num_threads(args.threads)
    if comm is not None:
        comm.Barrier()
    start = perf_counter()
    docs = list(documents(args.policies, rank, size))
    index = Index(docs, args.device, args.preprocess, args.threads)
    if args.device == "cuda":
        torch.cuda.synchronize()
    elif args.device == "mps":
        torch.mps.synchronize()
    if comm is not None:
        comm.Barrier()
    build_ms = (perf_counter() - start) * 1000
    counts = (len(docs), len(index.entries))
    shards = [counts] if comm is None else comm.gather(counts, root=0)
    pipeline = Pipeline(index, args.k, args.threads, comm, args.model)
    if rank:
        pipeline.serve()
        return
    with pipeline:
        output = {
            "device": args.device, "ranks": size, "threads_per_rank": args.threads,
            "preprocess": args.preprocess, "generator": args.model or "extractive",
            "platform": platform.platform(), "torch": str(torch.__version__),
            "policies": args.policies, "documents": sum(n for n, _ in shards),
            "chunks": sum(n for _, n in shards), "k": args.k,
            "index_build_ms": round(build_ms, 2),
        }
        if args.action == "ask":
            result = pipeline.ask(args.query)
            output.update(status=result.status, answer=result.answer, source=result.source,
                          query_flags=result.query_flags,
                          schema_rejections=result.schema_rejections,
                          excluded_sources={i: f for i, f in result.document_flags.items() if f},
                          retrieval_ms=round(result.retrieval_ms, 3),
                          end_to_end_ms=round(result.total_ms, 3))
        else:
            output.update(benchmark(pipeline, args.policies, args.queries, args.seed, args.warmup))
        print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
