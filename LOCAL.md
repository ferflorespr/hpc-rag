# Local incident search

The `local` command runs two open-weight models on this machine. There are no API keys or paid inference requests. Initial installation downloads packages and weights. Inference uses local disk, memory and electricity.

## First run on macOS

This workspace already has a virtual environment. On a new checkout, create one with `python3 -m venv .venv` first.

```sh
brew install ollama postgresql@17 pgvector
source .venv/bin/activate
python -m pip install -r requirements-local.txt
./local-stack setup
python main.py local index
python main.py local ask --query 'What happened in INC-1042?'
```

The tested combination is PostgreSQL 17 and pgvector 0.8.7. If using a different Homebrew release, make sure the pgvector package installs `vector.control` for your PostgreSQL major version. The [launcher](local-stack) selects the PostgreSQL 17 binaries on macOS.

After setup use `./local-stack start` to restart the services and `./local-stack stop` to stop them. No login service is registered. The database and weights persist under `~/.local/share/secure-rag`. The default demo uses [synthetic data](examples/incidents.jsonl), including a deliberately untrusted record. Indexing it screens out that record.

## Import local data

Use UTF-8 JSON Lines. Each line holds one report, log event or indicator. IDs must be unique within a collection. Choose `report`, `log` or `ioc` for the kind.

```json
{"id":"MAIL-47","kind":"log","text":"The gateway quarantined a message at 09:42 UTC."}
```

```sh
python main.py local index --collection lab --input "$HOME/private/incidents.jsonl"
python main.py local ask --collection lab < "$HOME/private/question.txt"
```

**Indexing replaces the named collection** in a transaction. Rejected documents are omitted. An invalid input or failed embedding rolls back the import. Keep sensitive files outside Git and cloud-synced folders. Use stdin for sensitive questions to avoid including them in shell history and process arguments. The terminal displays answers, IDs and evidence, so protect its output.

## How it works

1. The importer scans complete records, chunks accepted text at up to 500 characters, and batches up to eight chunks per request to [BGE-M3](https://ollama.com/library/bge-m3). The [Ollama embedding endpoint](https://docs.ollama.com/api/embed) supplies 1,024-dimensional dense vectors. The lexical component comes from PostgreSQL full-text search with a GIN index. This pipeline does not use BGE-M3's learned sparse or multi-vector outputs.
2. A worker scans the question while the coordinator embeds it and retrieves candidates. [pgvector cosine distance and PostgreSQL text search](https://github.com/pgvector/pgvector#hybrid-search) each contribute at most 24 hits. Reciprocal rank fusion sums `1 / (60 + rank)` across the lists. Only the selected collection is searched. A flagged question stops before Qwen3, and candidate chunks are screened again.
3. [Qwen3 0.6B](https://ollama.com/library/qwen3:0.6b) ranks up to five candidates in one prompt. The same general-purpose model generates a short cited answer from up to three selected chunks in a second call. When a question names an identifier and only one chunk matches, the pipeline returns the entire screened chunk as a labeled quote. This preserves exact identifiers and skips both Qwen calls. The other path uses prompted reranking. The dedicated Qwen3-Reranker checkpoint is not used. This small model fits the target 8 GB Mac and avoids a second model load.
4. [Structured JSON output](https://docs.ollama.com/capabilities/structured-outputs) constrains rankings and citations. The client checks source positions, rejects flagged answers and checks common incident IDs, domain names, IPv4 addresses and hashes against cited text. It returns source IDs, chunk numbers and evidence. Review the evidence before relying on an answer. The checks do not verify every factual claim or detect every injection.

## Data boundary and testing

PostgreSQL listens on a private Unix socket with peer authentication. Ollama binds to `127.0.0.1:11439` with [cloud features disabled](https://docs.ollama.com/faq#how-do-i-disable-ollamas-cloud-features). Model requests use fixed tags and direct HTTP connections with no proxy or redirects. No external inference fallback is configured. Local processes can access the unauthenticated Ollama endpoint. Collections are organizational labels within one local database, without tenant isolation. Database files, service logs, model cache and backups need normal host protections. This is a single-user prototype.

Run the live integration test after setup with the following command. It writes to a temporary transaction and rolls it back.

```sh
LOCAL_INTEGRATION=1 python -m unittest tests.test_local -v
```

The original [HPC benchmark](README.md#measured-results) uses a separate corpus, deterministic hashed embeddings and extractive answers. Its performance and detection scores do not describe this model stack. Each answered local query reports retrieval and screening, reranking and total wall time in milliseconds. A cold request may include model loading.

For a small end-to-end check run `python main.py local benchmark`. It imports the synthetic data under a reserved collection name and rolls back afterward. It times four clean questions, counts how often the expected source appears in the citations and checks a separate injection and an unknown incident. Expect timing variation from model loading. Citation hits do not prove the answer itself is correct. This sample is too small for a general accuracy estimate.

### Measured local run

On the 8 GB Apple M2, [the saved run](results/local.json) cited the expected source for 4 of 4 clean questions. Three answers used Qwen3 and one exact indicator lookup returned a direct quote. Median retrieval took 78.75 ms and median end-to-end latency was 1,990.85 ms. The importer excluded the injected report, the attack query was blocked and the unknown incident returned no evidence. These measurements include a mix of quote and generation paths, with one run per question.
