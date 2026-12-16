#!/bin/zsh
set -eu
cd "${0:A:h}"
umask 077
if [[ -z "${SUPABASE_DB_PASSWORD:-}" ]]; then
    read -rs 'SUPABASE_DB_PASSWORD?Supabase database password (hidden, viewer session only): '
    print
    export SUPABASE_DB_PASSWORD
fi
if [[ -z "$SUPABASE_DB_PASSWORD" ]]; then
    print 'A database password is required to launch the Supabase viewer.'
    exit 1
fi
print 'Local viewer at http://127.0.0.1:8501/ · Open Healthcare for database metrics.'
exec .venv/bin/python -m streamlit run secure_rag/viewer/app.py --server.address 127.0.0.1 --server.port 8501
