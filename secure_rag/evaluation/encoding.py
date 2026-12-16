"""Build a reusable, label-blind search matrix in bounded memory."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter

from .dataset import ROOT

ENCODER = ROOT.parent / "encode"
DIM = 1024


def encode(folder=ROOT, threads=2):
    folder = Path(folder)
    meta = json.loads((folder / "manifest.json").read_text())
    size = max(map(int, meta["tiers"]))
    if not ENCODER.is_file():
        raise FileNotFoundError("Run make build/encode first")
    start = perf_counter()
    digest = hashlib.sha256()
    (folder / "index.json").unlink(missing_ok=True)
    env = {k: v for k, v in os.environ.items() if k != "SUPABASE_DB_PASSWORD"}
    env["OMP_NUM_THREADS"] = str(threads)
    for src, name, key in (("corpus", "vectors", "text"), ("queries", "questions", "question")):
        path = folder / f"{name}.f32"
        n = 0
        with (folder / f"{src}.jsonl").open("rb") as rows, path.open("wb") as out:
            with subprocess.Popen([ENCODER], stdin=subprocess.PIPE, stdout=out, env=env) as proc:
                for line in rows:
                    if src == "corpus":
                        digest.update(line)
                    text = json.loads(line)[key].replace("\n", " ").replace("\r", " ")
                    proc.stdin.write((text + "\n").encode())
                    n += 1
                proc.stdin.close()
                if proc.wait() != 0 or path.stat().st_size != n * DIM * 4:
                    raise RuntimeError("Incomplete vector matrix")
        if src == "corpus" and (n != size or digest.hexdigest() != meta["tiers"][str(size)]["sha256"]):
            raise ValueError("Corpus does not match its manifest")
    info = dict(sha256=digest.hexdigest(), dimensions=DIM, encoder="signed-fnv1a-v1",
                seconds=round(perf_counter()-start, 3), threads=threads)
    (folder / "index.json").write_text(json.dumps(info, indent=2) + "\n")
    return info
