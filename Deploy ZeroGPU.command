#!/bin/zsh
set -eu
cd "${0:A:h}"
umask 077
export HF_HUB_DISABLE_TELEMETRY=1
exec .venv/bin/python -m deployment.deploy --zero
