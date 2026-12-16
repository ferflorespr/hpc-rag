"""Inspect the identity of a token without logging in or saving the token."""
from getpass import getpass
import json
from pathlib import Path

from huggingface_hub import HfApi


def main():
    expected = input("Expected Hugging Face username (or Enter to just show the account): ").strip().lstrip("@")
    token = getpass("Hugging Face token, hidden and discarded after this check: ").strip()
    try:
        api = HfApi(endpoint="https://huggingface.co")
        who = api.whoami(token=token, cache=False)
        username = who["name"]
        result = dict(username=username, matches_expected=expected.casefold() == username.casefold()
                      if expected else None, is_pro=who.get("isPro"),
                      token_role=who.get("auth", {}).get("accessToken", {}).get("role"))
    except Exception as exc:
        result = dict(error=type(exc).__name__, code=getattr(getattr(exc, "response", None), "status_code", None))
    path = Path(__file__).resolve().parents[1] / "build/huggingface/identity.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result) + "\n")
    print(result)


if __name__ == "__main__":
    main()
