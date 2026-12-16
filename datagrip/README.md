# Supabase in DataGrip

Use a new project for the synthetic demo. The local PostgreSQL database stays in place. The SQL files include only the four screened fixtures and their BGE-M3 embeddings.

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

The launcher runs `python main.py supabase configure` for you. After configuring, the following commands use the same verified TLS endpoint. The setup command is an alternative to the first two SQL files. Each command prompts for your database password with input hidden.

```sh
source .venv/bin/activate
python main.py supabase setup
./local-stack start
python main.py supabase ask --query 'What happened in INC-1042?'
```

The cloud query uses a read-only transaction. It sends **search terms and the query embedding** to Supabase, including for questions that the concurrent scanner later blocks. Use synthetic questions here. BGE-M3 and Qwen3 run locally. Keep sensitive information in `python main.py local`. The profile and DataGrip metadata are ignored by Git.
