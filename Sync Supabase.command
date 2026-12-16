#!/bin/zsh
set -eu
cd "${0:A:h}"
umask 077
print 'Synchronize measurements and chunk metadata in the configured Supabase secure_rag schema.'
print 'Text, queries, credentials and embeddings are excluded from the upload.'
if [[ -z "${SUPABASE_DB_PASSWORD:-}" ]]; then
    read -rs 'SUPABASE_DB_PASSWORD?Supabase database password (hidden): '
    print
    export SUPABASE_DB_PASSWORD
fi
set -o pipefail
mkdir -p build/health
.venv/bin/python -u main.py evaluate sync 2>&1 | tee build/health/sync.log
print 'Sync verified. Use View Supabase.command to launch the dashboard if it is not running.'
unset SUPABASE_DB_PASSWORD
