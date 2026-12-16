"""Reproduce the paired census in row order and export only metadata."""
import hashlib
import json

from .audit import audit
from .dataset import ROOT
from .detector import train


def prepare_metadata(report, workers=4, folder=ROOT):
    if report["manifest"] != json.loads((folder / "manifest.json").read_text()):
        raise ValueError("Detector report and local corpus differ")
    candidate, development = train(folder)
    if development != report["development"]:
        raise ValueError("Detector calibration differs from the recorded experiment")
    target = folder / "chunk_metadata.jsonl"
    tmp = target.with_suffix(".tmp")
    with tmp.open("w") as output:
        audit_result = audit(folder, workers, candidate, output)
    for key in ("rules", "tiers"):
        if audit_result[key] != report["audit"][key]:
            raise ValueError("Reproduced detector counts differ from the report")
    tmp.replace(target)
    with target.open("rb") as data:
        digest = hashlib.file_digest(data, "sha256").hexdigest()
    return digest


def metadata_digest(report, folder=ROOT):
    """Reuse only metadata bound to this exact corpus and detector audit."""
    stamp = folder / "metadata_stamp.json"
    data = folder / "chunk_metadata.jsonl"
    fields = [report[k] for k in ("manifest", "audit", "development")]
    signature = hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()
    if stamp.is_file() and data.is_file():
        saved = json.loads(stamp.read_text())
        if saved["signature"] == signature:
            with data.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() == saved["digest"]:
                    return saved["digest"]
    digest = prepare_metadata(report, folder=folder)
    stamp.write_text(json.dumps(dict(signature=signature, digest=digest)))
    return digest
