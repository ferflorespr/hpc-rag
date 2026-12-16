"""Reproducible healthcare benchmark CLI."""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

from ..evaluation.dataset import ROOT, TIERS, build

REPORT = ROOT.parents[1] / "results" / "health.json"


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def compare(args):
    import torch

    audit = read(ROOT / "audit.json")
    manifest = read(ROOT / "manifest.json")
    index = read(ROOT / "index.json")
    if audit["tiers"].keys() != manifest["tiers"].keys():
        raise ValueError("Re-run evaluate audit for the current tiers")
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    elif torch.backends.mps.is_available():
        devices.append("mps")
    if args.ranks > 1:
        devices.append("mpi")
    runs = {}
    for label in devices:
        mpi = label == "mpi"
        cmd = [sys.executable, str(ROOT.parents[1] / "main.py"), "evaluate", "run",
               "--queries", str(args.queries), "--warmup", str(args.warmup), "--k", str(args.k),
               "--threads", str(max(1, args.threads // args.ranks) if mpi else args.threads)]
        if mpi:
            cmd = ["mpiexec", "-n", str(args.ranks), *cmd, "--mpi"]
        else:
            cmd.extend(["--device", label])
        subprocess.run(cmd, check=True)
        runs[label] = read(ROOT / f"{label}.json")
    save(REPORT, dict(platform=platform.system(), architecture=platform.machine(),
                      manifest=manifest, index=index, audit=audit, runs=runs))
    print("Report saved to", REPORT)


def detectors(args):
    from ..evaluation.detector import train
    from ..evaluation.audit import audit

    manifest = read(ROOT / "manifest.json")
    candidate, development = train(
        max_fpr=args.max_dev_fpr,
        sweep=args.calibration_only,
        word_bigrams=args.word_bigrams,
        tfidf=args.tfidf or args.tfidf_local,
        tfidf_local=args.tfidf_local
    )
    print("Development", development, flush=True)
    if args.calibration_only:
        return
    counts = audit(workers=args.workers, candidate=candidate)
    # Import PyTorch only after the audit processes have exited.
    from ..evaluation.runner import run
    retrieval = run(args.device, args.threads, args.k, args.queries, args.warmup,
                    candidate=candidate)
    if read(ROOT / "manifest.json") != manifest:
        raise RuntimeError("Corpus changed during detector comparison")
    path = REPORT.with_name("detectors.json")
    save(path, dict(development=development, manifest=manifest, audit=counts, retrieval=retrieval))
    print("Detector comparison saved to", path)


def main(argv):
    parser = argparse.ArgumentParser(prog="python main.py evaluate")
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--size", choices=TIERS, type=int, default=max(TIERS))
    prepare.add_argument("--rate", type=float, default=.10)
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument("--threads", type=int, default=2)
    sub.add_parser("audit").add_argument("--workers", type=int, default=3)
    run = sub.add_parser("run")
    run.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    run.add_argument("--mpi", action="store_true")
    comp = sub.add_parser("compare")
    comp.add_argument("--ranks", type=int, default=2)
    experiment = sub.add_parser("detectors", help="Compare rules and learned word scores locally")
    experiment.add_argument("--workers", type=int, default=4)
    experiment.add_argument("--max-dev-fpr", type=float, default=0.02)
    experiment.add_argument("--calibration-only", action="store_true")
    experiment.add_argument("--word-bigrams", action="store_true")
    experiment.add_argument("--tfidf", action="store_true")
    experiment.add_argument("--tfidf-local", action="store_true")
    experiment.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    for command in (run, comp, experiment):
        command.add_argument("--threads", type=int, default=2)
        command.add_argument("--queries", type=int, default=100, help="Maximum cases per batch")
        command.add_argument("--warmup", type=int, default=3)
        command.add_argument("--k", type=int, default=5)
    sub.add_parser("sync", help="Sync paired reports and chunk metadata to Supabase")
    sub.add_parser("publish", help="Publish just the original benchmark aggregates")
    args = parser.parse_args(argv)
    if args.command in ("publish", "sync"):
        from ..evaluation.storage import publish
        import psycopg
        if not os.environ.get("SUPABASE_DB_PASSWORD"):
            parser.error("Set SUPABASE_DB_PASSWORD in the current shell first")
        try:
            health = read(REPORT)
            if args.command == "sync":
                from ..evaluation.chunks import metadata_digest
                from ..evaluation.cloud import sync
                detector = read(REPORT.with_name("detectors.json"))
                # Don't pass the password into preprocessing workers.
                password = os.environ.pop("SUPABASE_DB_PASSWORD")
                try:
                    digest = metadata_digest(detector)
                finally:
                    os.environ["SUPABASE_DB_PASSWORD"] = password
                result = sync(health, detector, digest)
            else:
                result = publish(health)
            print(json.dumps(result))
        except psycopg.Error as exc:
            parser.error(f"Supabase {type(exc).__name__}. Check the host, password and schema.")
        except ValueError as exc:
            parser.error(str(exc))
        except (OSError, KeyError, TypeError):
            parser.error("Check results/health.json and the configured Supabase profile.")
        return
    os.environ.pop("SUPABASE_DB_PASSWORD", None)
    for name in ("ranks", "threads", "queries", "workers", "k"):
        if getattr(args, name, 1) < 1:
            parser.error(f"--{name} must be positive")
    if getattr(args, "warmup", 0) < 0:
        parser.error("--warmup must be nonnegative")
    if args.command == "detectors":
        if args.tfidf and args.tfidf_local:
            parser.error("Select one TF-IDF mode")
        if (args.tfidf or args.tfidf_local) and args.word_bigrams:
            parser.error("TF-IDF already includes word bigrams")
        detectors(args)
    elif args.command == "prepare":
        from ..evaluation.encoding import encode
        subprocess.run(["make", "build/encode"], cwd=ROOT.parents[1], check=True)
        build(args.size, args.rate, args.seed)
        print(encode(threads=args.threads))
    elif args.command == "audit":
        from ..evaluation.audit import audit
        save(ROOT / "audit.json", audit(workers=args.workers))
    elif args.command == "compare":
        compare(args)
    else:
        from ..evaluation.runner import run as benchmark
        comm = None
        if args.mpi:
            from mpi4py import MPI
            comm = MPI.COMM_WORLD
        report = benchmark(args.device, args.threads, args.k, args.queries, args.warmup, comm)
        if report:
            save(ROOT / ("mpi.json" if args.mpi else f"{args.device}.json"), report)
