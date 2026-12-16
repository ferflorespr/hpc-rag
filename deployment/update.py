"""Update only the allowlisted code of an existing ZeroGPU deployment."""
from pathlib import Path
import time
import re
import os
from tempfile import TemporaryDirectory

from huggingface_hub import HfApi

from .deploy import STATE, prompt, stage_zero, status


def update():
    repo = (STATE / "gradio-repo.txt").read_text().strip()
    print("Update the public ZeroGPU app at", repo)
    while True:
        token = prompt("HF_TOKEN", "Paste only the Hugging Face hf_ token (hidden): ")
        if re.fullmatch(r"hf_[a-zA-Z0-9]+", token):
            break
        print("Expected an ASCII token starting with hf_. Copy its value from the token manager.")
        if os.getenv("HF_TOKEN"):
            raise ValueError("Invalid HF_TOKEN")
    api = HfApi(endpoint="https://huggingface.co", token=token)
    if repo != api.whoami()["name"] + "/trace-secure-rag":
        raise ValueError("Different account")
    info = api.space_info(repo)
    if info.private or info.sdk != "gradio":
        raise ValueError("Unexpected target")
    url = f"https://huggingface.co/spaces/{repo}"
    try:
        diagnostics = set()
        for line in api.fetch_space_logs(repo):
            for label in ("quota", "GPU duration", "No GPU", "timeout", "CUDA out of memory", "RetrievalError"):
                if label.casefold() in line.casefold():
                    diagnostics.add(label)
        (STATE / "previous-error-categories.txt").write_text("\n".join(sorted(diagnostics)))
    except Exception:
        print("Previous runtime logs unavailable.")
    with TemporaryDirectory() as folder:
        stage_zero(Path(folder))
        commit = api.upload_folder(repo_id=repo, repo_type="space", folder_path=folder,
                                   commit_message="Handle GPU request failures with live CPU inference and visible service status")
    status("Updated ZeroGPU code", url=url, revision=commit.oid)
    for _ in range(90):
        time.sleep(10)
        runtime = api.get_space_runtime(repo)
        state = runtime.stage.value if hasattr(runtime.stage, "value") else str(runtime.stage)
        status(state, url=url, revision=commit.oid)
        if state in ("RUNNING", "BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR"):
            break


if __name__ == "__main__":
    try:
        update()
    except Exception as exc:
        status(f"Update stopped: {type(exc).__name__}")
        raise SystemExit(1)
