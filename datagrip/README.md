# Supabase in DataGrip

Use a new project for the synthetic demo. The local PostgreSQL database stays in place. The demo contains four screened fixtures and their BGE-M3 embeddings. Healthcare measurements and metadata use separate tables in the same schema.

## Connect on this Mac

1. In [Supabase](https://supabase.com/dashboard/new), choose a free organization and create `secure-rag`. Save the database password in your password manager.
2. In the project, open **Connect → Session pooler → View parameters**. Use the displayed **User** and **Host**. The [session pooler](https://supabase.com/docs/guides/database/connecting-to-postgres) uses port 5432 and the database name is `postgres`.
3. Close this DataGrip project if already open. Double-click [Connect DataGrip.command](../Connect%20DataGrip.command) in Finder. Paste only the User and Host at the prompts. The launcher creates a DataGrip profile and opens this directory.
4. Open **File → Data Sources → Secure RAG • Supabase**. The JDBC URL supplies the username, host and TLS verification parameters. If prompted, set the User to the exact pooler username. Enter the **database password** in DataGrip's Password field. Keep passwords out of URLs, screenshots, source files and chat. Download the PostgreSQL driver if prompted and select **Test Connection**.
5. Check the **Schemas** tab and select `secure_rag` after running the SQL below. Refresh Database Explorer to see **secure_rag → tables → incident_chunks**.

The profile uses `sslmode=verify-full` with the [Supabase root certificate](https://supabase-downloads.s3-ap-southeast-1.amazonaws.com/prod/ssl/prod-ca-2021.crt). If configuring the connection manually, use [SSH/SSL → Use SSL → Full Verification](https://www.jetbrains.com/help/datagrip/configuring-ssh-and-ssl.html) and select [prod-ca-2021.crt](prod-ca-2021.crt) as the CA file.

## Load and inspect

Run each file against the new project using DataGrip's **Run SQL Script** action.

1. [01_schema.sql](01_schema.sql) enables pgvector in `extensions`, creates the `secure_rag` schema, enables row-level security and denies access to the default web roles. The setup uses the project database owner. Keep this schema outside the exposed Data API schemas.
2. [02_demo.sql](02_demo.sql) inserts the four synthetic records and skips existing keys. No local database access or model downloads are required.
3. [03_inspect.sql](03_inspect.sql) shows the database identity, vector dimensions, similarity scores and an indicator lookup. Expect four rows with dimension 1024 and one match for `192.0.2.72`.

## Optional Python client

If you already ran the SQL scripts in DataGrip, skip `setup`. You can use a direct endpoint by supplying the project reference and matching `db.PROJECT_REF.supabase.co` hostname to `configure`. Run `python main.py supabase check` to verify the four expected demo records and 1,024-dimensional vectors in a read-only transaction. This check works without Ollama.

The launcher runs `python main.py supabase configure` for you. After configuring, the following commands use the same verified TLS endpoint. The setup command is an alternative to the first two SQL files. The CLI and Streamlit use `SUPABASE_DB_PASSWORD` when set. Otherwise the demo asks for hidden input. DataGrip manages its own password.

```sh
source .venv/bin/activate
python main.py supabase setup
./local-stack start
python main.py supabase ask --query 'What happened in INC-1042?'
```

The cloud query uses a read-only transaction. It sends **search terms and the query embedding** to Supabase, including for questions that the concurrent scanner later blocks. Use synthetic questions here. BGE-M3 and Qwen3 run locally. Keep sensitive information in `python main.py local`. The profile and DataGrip metadata are ignored by Git.

## Healthcare measurements

**Select the `secure_rag` schema** in the Supabase Table Editor. In DataGrip, select the same schema under **Data Source Properties → Schemas**, apply and refresh Database Explorer. Run [07_cloud_check.sql](07_cloud_check.sql) in DataGrip or Supabase SQL Editor for the row counts, a breakdown by source and detector measurements.

| Table in secure_rag | First full sync | Contents |
|---|---:|---|
| incident_chunks | 4 | Existing synthetic demo with embeddings |
| health_benchmarks | 54 | Backend, corpus tier, query batch and screening mode |
| health_runs | 1 | Versioned dashboard metrics and checksums |
| detector_benchmarks | 24 | Both detectors, sequential and parallel, both batches and all tiers |
| health_chunks | 500,000 | Chunk ID, PubMed IDs, insertion label, source category, attack reference and both decisions |

The 10k and 100k tiers are the first rows of the 500k snapshot ordered by `chunk_id`. Filter by `run_id` and `chunk_id < 10000` or `chunk_id < 100000`. The healthcare upload excludes raw text, queries, prompts and vectors. The existing incident demo is separate.

On this Mac, [Sync Supabase.command](../Sync%20Supabase.command) uploads the latest paired experiment. [View Supabase.command](../View%20Supabase.command) opens Streamlit with the cloud source selected. Each prompts privately for the database password if needed. Close the viewer terminal to end the session. For the equivalent CLI workflow in zsh, use the following commands.

```zsh
source .venv/bin/activate
read -rs 'SUPABASE_DB_PASSWORD?Supabase database password (hidden): '
echo
export SUPABASE_DB_PASSWORD
python main.py evaluate sync
python -m streamlit run secure_rag/viewer/app.py
unset SUPABASE_DB_PASSWORD
```

The sync requires matching reports from `evaluate compare` and `evaluate detectors` plus the prepared corpus. It regenerates chunk metadata on a cache miss, checks both detector audits, applies [04_benchmark.sql](04_benchmark.sql) and [06_healthcare.sql](06_healthcare.sql), then verifies the snapshot on a new connection. Identical snapshots are skipped. A new snapshot stores another set of chunk records, so check available capacity before syncing distinct runs. The older `evaluate publish` command only uploads original performance measurements. Use [05_results.sql](05_results.sql) to inspect those.

The viewer reads aggregate fields from the latest committed `health_runs` row in a read-only transaction. When Supabase is selected, connection errors are shown without falling back to local files. Select **Local files** for offline measurements. The Python client reads the process environment and DataGrip manages its own password.
