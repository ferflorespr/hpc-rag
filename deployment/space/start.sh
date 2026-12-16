#!/bin/sh
set -eu
: "${SUPABASE_REF:?missing project}" "${SUPABASE_PUBLISHABLE_KEY:?missing public key}" "${TRACE_READER_KEY:?missing reader key}"
env -u SUPABASE_PUBLISHABLE_KEY -u TRACE_READER_KEY -u HF_TOKEN ollama serve &
pid=$!
for i in $(seq 1 60); do
    if ollama list >/dev/null 2>&1; then break; fi
    kill -0 "$pid" || exit 1
    sleep 1
done
ollama show bge-m3:567m >/dev/null
ollama show qwen3:0.6b >/dev/null
exec python -m streamlit run secure_rag/viewer/app.py --server.headless=true \
    --server.address=0.0.0.0 --server.port=7860 --server.enableCORS=true \
    --server.enableXsrfProtection=true --server.fileWatcherType=none \
    --browser.gatherUsageStats=false --client.showErrorDetails=none --client.toolbarMode=minimal
