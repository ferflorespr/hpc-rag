#!/bin/bash
set -eu
cd "$(dirname "$0")"
echo 'Use Connect → Session pooler → View parameters in Supabase.'
echo 'Enter only the User and Host here. Enter your password in DataGrip.'
.venv/bin/python main.py supabase configure
open -a DataGrip "$PWD/datagrip"
