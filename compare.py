"""Run identical workloads in separate processes and save auditable results."""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import torch

from secure_rag.controllers.hpc import positive

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policies", type=positive, default=4096)
    parser.add_argument("--queries", type=positive, default=240)
    parser.add_argument("--threads", type=positive, default=2)
    parser.add_argument("--ranks", type=positive, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "comparison.json")
    parser.add_argument("--skip-mpi", action="store_true")
    args = parser.parse_args()
    if args.ranks < 2:
        parser.error("--ranks must be at least 2")
    base = [sys.executable, str(ROOT / "main.py"), "benchmark",
            "--policies", str(args.policies), "--queries", str(args.queries),
            "--seed", str(args.seed)]
    threaded = base + ["--threads", str(args.threads), "--preprocess", "openmp"]
    runs = {"CPU (1 thread)": base + ["--threads", "1", "--preprocess", "python"],
            "CPU (OpenMP)": threaded}
    skipped = {}
    for name, available in (("cuda", torch.cuda.is_available()),
                            ("mps", torch.backends.mps.is_available())):
        if available:
            runs[name.upper()] = threaded + ["--device", name]
        else:
            skipped[name.upper()] = "device unavailable"
    if not args.skip_mpi and shutil.which("mpiexec"):
        runs["MPI CPU"] = ["mpiexec", "-n", str(args.ranks)] + threaded + ["--mpi"]
    else:
        skipped["MPI CPU"] = "disabled" if args.skip_mpi else "mpiexec not found"

    report = {"skipped": skipped, "runs": {}}
    print(f"{'Strategy':18} {'Build ms':>10} {'Search p50':>12} {'Total p95':>12} {'QPS':>10} {'Hit@k':>9}")
    for label, command in runs.items():
        raw = subprocess.check_output(command, text=True)
        row = report["runs"][label] = json.loads(raw)
        print(f"{label:18} {row['index_build_ms']:10.2f} "
              f"{row['retrieval_ms']['p50']:12.3f} {row['end_to_end_ms']['p95']:12.3f} "
              f"{row['queries_per_second']:10.2f} {row['clean_hit_at_k']:9.2%}", flush=True)
    for label, reason in skipped.items():
        print(f"Skipped {label} ({reason})")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
