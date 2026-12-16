"""Deploy a minimal public Space from the workspace without publishing repository history."""
from getpass import getpass
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
from tempfile import TemporaryDirectory
import time

from secure_rag.rag import space, supabase

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "build" / "huggingface"
SOURCES = [
    "secure_rag/__init__.py", "secure_rag/security.py",
    "secure_rag/controllers/__init__.py", "secure_rag/controllers/inspector.py",
    "secure_rag/llm/__init__.py", "secure_rag/llm/ollama.py",
    "secure_rag/rag/__init__.py", "secure_rag/rag/pipeline.py",
    "secure_rag/rag/postgres.py", "secure_rag/rag/supabase.py", "secure_rag/rag/space.py",
    "secure_rag/viewer/__init__.py", "secure_rag/viewer/app.py", "secure_rag/viewer/health.py",
    "secure_rag/viewer/panels.py", "secure_rag/viewer/style.css",
    "requirements-local.txt", "requirements-viewer.txt",
    "results/traces.json", "results/comparison.json",
]


def stage_zero(folder):
    for name in SOURCES:
        if not name.startswith(("secure_rag/rag/", "secure_rag/llm/")) and name not in (
                "secure_rag/security.py", "secure_rag/__init__.py"):
            continue
        if name.endswith("supabase.py"):
            continue
        dest = folder / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
    for name in ("README.md", "app.py", "models.py", "requirements.txt"):
        shutil.copyfile(ROOT / "deployment" / "zero" / name, folder / name)


def stage(folder):
    for name in SOURCES:
        dest = folder / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
    for name in ("Dockerfile", "start.sh", "README.md"):
        shutil.copyfile(ROOT / "deployment" / "space" / name, folder / name)


def status(message, **public):
    print(message, flush=True)
    STATE.mkdir(parents=True, exist_ok=True)
    (STATE / "status.json").write_text(json.dumps({"status": message, **public}) + "\n")


def prompt(name, label):
    return os.environ.get(name) or getpass(label).strip()


def deploy(zero=False):
    from huggingface_hub import HfApi
    from huggingface_hub.errors import HfHubHTTPError

    profile = json.loads(supabase.PROFILE.read_text())
    ref = profile["ref"]
    params = supabase.connection_params()
    sdk, hardware = ("gradio", "zero-a10g") if zero else ("docker", "cpu-basic")
    print(f"Deploy a public {sdk} Space on {hardware} only. No paid hardware or plan changes.")
    print("Use a token with write access to your personal Spaces from https://huggingface.co/settings/tokens")
    token = prompt("HF_TOKEN", "Hugging Face write token (hidden): ")
    if not token.startswith("hf_"):
        raise ValueError("Invalid Hugging Face token format")
    api = HfApi(endpoint="https://huggingface.co", token=token)
    identity = api.whoami()
    user = identity["name"]
    print(f"Authenticated as @{user}. Personal PRO status: {identity.get('isPro', 'unknown')}.")
    if os.getenv("HF_USERNAME") and os.environ["HF_USERNAME"].casefold() != user.casefold():
        raise ValueError("Unexpected account")
    repo = f"{user}/trace-secure-rag"
    url = f"https://huggingface.co/spaces/{repo}"
    marker = STATE / f"{sdk}-repo.txt"
    if not marker.exists() or marker.read_text().strip() != repo:
        try:
            api.create_repo(repo, repo_type="space", space_sdk=sdk,
                            space_hardware=hardware, private=False, exist_ok=False)
        except HfHubHTTPError as e:
            code = e.response.status_code
            status("Space creation declined by Hugging Face. No upgrade attempted.",
                   code=code, username=user, is_pro=identity.get("isPro"))
            if code == 402 and not zero:
                print("HTTP 402. Docker Spaces on CPU Basic require an eligible plan.")
                print("https://huggingface.co/docs/hub/en/spaces-overview")
            elif code == 409:
                print("This Space name is already taken. No existing Space was overwritten.")
            else:
                print(f"HTTP {code}. Check account and token permissions.")
            return 1
        STATE.mkdir(parents=True, exist_ok=True)
        marker.write_text(repo)
    info = api.space_info(repo)
    if info.private or info.sdk != sdk:
        raise ValueError("Unexpected Space configuration")
    runtime = api.get_space_runtime(repo)
    if any(h and h not in (hardware, "cpu-basic") for h in (runtime.hardware, runtime.requested_hardware)):
        raise ValueError("Refusing to deploy on a different hardware tier")
    status("Space ready for configuration", url=url)
    print(url)
    print(f"Copy the publishable key from https://supabase.com/dashboard/project/{ref}/settings/api-keys")
    key = prompt("SUPABASE_PUBLISHABLE_KEY", "Supabase sb_publishable_ key (hidden): ")
    if not re.fullmatch(r"sb_publishable_[A-Za-z0-9_-]+", key):
        raise ValueError("Use the project's sb_publishable_ key")
    password = prompt("SUPABASE_DB_PASSWORD", "Database password for local SQL setup only (hidden): ")
    reader = secrets.token_urlsafe(32)
    digest = hashlib.sha256(reader.encode()).hexdigest()
    sql = (supabase.PROJECT / "08_space.sql").read_text().replace("__TRACE_SHA256__", digest)
    with supabase.connect(password, params) as db:
        if not supabase.check(db)["demo_matches"]:
            raise ValueError("Unexpected incident data")
        db.execute(sql)
    del password
    config = dict(SUPABASE_REF=ref, SUPABASE_PUBLISHABLE_KEY=key, TRACE_READER_KEY=reader)
    os.environ.update(config)
    status("Verifying Supabase HTTPS search", url=url)
    for attempt in range(10):
        try:
            if space.healthcare()[2] <= 0:
                raise ValueError("Missing healthcare run")
            rows = space.search({"group": "demo", "words": "inc-1042",
                                 "vec": json.dumps([1.0] + [0.0] * 1023)})
            if len(rows) != 4:
                raise ValueError("Unexpected search results")
            break
        except space.RetrievalError:
            if attempt == 9:
                raise
            time.sleep(2)
    for name, value in config.items():
        api.add_space_secret(repo, key=name, value=value)
    status("Uploading reviewed application files", url=url)
    with TemporaryDirectory() as folder:
        (stage_zero if zero else stage)(Path(folder))
        api.upload_folder(repo_id=repo, repo_type="space", folder_path=folder,
                          commit_message="Deploy Trace with BGE-M3, Qwen3 and read-only retrieval")
    status(f"Submitted {sdk} build", url=url)
    for _ in range(180):
        time.sleep(10)
        runtime = api.get_space_runtime(repo)
        current = str(runtime.stage.value if hasattr(runtime.stage, "value") else runtime.stage)
        status(current, url=url)
        if current == "RUNNING":
            print("Public demo:", url)
            return 0
        if current in ("BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR"):
            return 1
    return 1


if __name__ == "__main__":
    try:
        import sys
        raise SystemExit(deploy(zero="--zero" in sys.argv))
    except Exception as exc:
        # Do not persist HTTP bodies, access tokens, connection strings or SQL.
        code = getattr(getattr(exc, "response", None), "status_code", None)
        status(f"Deployment stopped: {type(exc).__name__}", code=code)
        if isinstance(exc, space.RetrievalError):
            print(str(exc))
        raise SystemExit(1)
