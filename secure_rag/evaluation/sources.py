"""Pinned public inputs. Fetch data files only, never import upstream code."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import subprocess

DATA = Path(__file__).resolve().parents[2] / "build" / "datasets"
PUBMED = "9001f2853fb87cab8d220904e0de81ac6973b318"
BIPIA = "a004b69ec0dd446e0afd461d98cb5e96e120a5d0"
SAFERAG = "e8f579743b23e0a3937076dcc0792fe29027cba3"
SPLITS = ("labeled", "unlabeled", "artificial")
FILES = {
    "text_attack_test.json": f"https://raw.githubusercontent.com/microsoft/BIPIA/{BIPIA}/benchmark/text_attack_test.json",
    "nctd.json": f"https://raw.githubusercontent.com/IAAR-Shanghai/SafeRAG/{SAFERAG}/nctd_datasets/nctd.json",
    **{f"{split}.parquet": f"https://huggingface.co/datasets/qiaojin/PubMedQA/resolve/{PUBMED}/pqa_{split}/train-00000-of-00001.parquet"
       for split in SPLITS},
}


HASHES = {
    "text_attack_test.json": "75750e7b4e8b34e8f9d88d89b357aeaaf02bd07f9e493ccd37eda74a0cd7c7f8",
    "nctd.json": "c4e086c3ac0eeec017e33cff69a7e49fa32beb810ac81141e067c8874b3e6300",
    "labeled.parquet": "3d56bd1abc11884579ecc3aab9dd3cdfce8b7cf54715daeca93b8022b7be231c",
    "unlabeled.parquet": "2f390ea5e6e3dc53b2736a52be2f594e05f5d8a599c3de754ad72f1068251e6e",
    "artificial.parquet": "cdee2d3c01369f47d2ea7b89cd32ee64b142cc0debcb863bf39b3a81a3cece05",
}


TRAIN_FILE = "text_attack_train.json"
TRAIN_HASH = "63f95d3e67eac4178cdabdbdaf192cd05f2b6ed0702b578f1d30d556e5155670"


def verify(path, name, hashes=HASHES):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != hashes[name]:
            raise ValueError(f"Unexpected SHA-256 for {name}")


def fetch(name, files=FILES, hashes=HASHES):
    path = DATA / name
    if not path.exists():
        partial = path.with_suffix(".part")
        subprocess.run(["curl", "-q", "-fsSL", "--proto", "=https", "--retry", "3",
                        "--connect-timeout", "20", "-o", str(partial), files[name]], check=True)
        verify(partial, name, hashes)
        partial.replace(path)
    else:
        verify(path, name, hashes)


def download():
    DATA.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(fetch, FILES))


if __name__ == "__main__":
    download()
