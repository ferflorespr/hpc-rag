# Public Trace deployment

## Gradio on ZeroGPU

The public [Trace Space](https://huggingface.co/spaces/ferflorespr/trace-secure-rag) runs the question inspector with the [Qwen3‑0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) and [BGE-M3](https://huggingface.co/BAAI/bge-m3) checkpoints. The hosted implementation loads pinned Transformers revisions on shared GPU hardware. The original Mac version uses Ollama with different precision, so wording and ordering may differ. A visitor needs no database login. [ZeroGPU](https://huggingface.co/docs/hub/spaces-zerogpu) applies visitor quotas and can queue requests or sleep when inactive. If GPU allocation or inference fails, the query runs once on the Space CPU using the same checkpoints. This can take longer, especially the first time. The pipeline trace records the compute device and service status.

Launch [Deploy ZeroGPU.command](../Deploy%20ZeroGPU.command) or run `.venv/bin/python -m deployment.deploy --zero`. Use the same prerequisites and private credentials as the Docker workflow below. Deployment sends only the Gradio entrypoint, model adapter, dependency declarations and shared Python retrieval, screening and validation code. The public package omits the saved demo responses, deployment utilities, SQL files, project profile, raw benchmark data, and credentials. The public app gets its secrets from Hugging Face at runtime.

For a code-only update, run [Update ZeroGPU.command](../Update%20ZeroGPU.command) with a write token for the existing Space. It preserves the deployed Secrets, SQL and hardware.

On full redeployment, the launcher uses the existing deployment marker in ignored `build/huggingface/` and checks the SDK and hardware. A fresh checkout will refuse to overwrite an existing Space of the same name. The regular deployment command rotates the Supabase reader key. A failed rotation can interrupt a previously deployed app, so keep the public endpoint under test during updates.

## Alternative Docker deployment

The Docker deployment packages the Streamlit viewer, the existing Python RAG pipeline, and a CPU Ollama server in one [Hugging Face Docker Space](https://huggingface.co/docs/hub/spaces-sdks-docker). The two pinned model blobs are BGE-M3 567M and Qwen3 0.6B. The model service is reachable only on the container loopback interface. The visitor only needs a browser.

## Access and cost

Check the [Hugging Face account rules](https://huggingface.co/docs/hub/en/spaces-overview) first. CPU Basic has no hourly charge, but creating a Docker Space requires an eligible subscription. The launcher requests CPU Basic and stops on a refusal. It never changes the account plan. Idle hardware can sleep. Cold starts take longer.

## Verify your account

Run `.venv/bin/python -m deployment.account` to check which username owns a token. The check uses the Hugging Face identity endpoint and saves only a status summary under ignored `build/huggingface/`. Set `HF_USERNAME` to your intended personal account name to stop deployment on an account mismatch. A [write token](https://huggingface.co/docs/hub/security-tokens) grants repository access within the account's existing permissions.

## Deployment from this workspace

1. Use the existing Supabase profile and synced data. Install the deployment tools with `.venv/bin/python -m pip install -r deployment/requirements.txt -r requirements-viewer.txt`.
2. Run [Deploy Hugging Face.command](../Deploy%20Hugging%20Face.command) or `.venv/bin/python -m deployment.deploy`. The launcher asks for a personal [write token](https://huggingface.co/settings/tokens), the project's `sb_publishable_` key and the database password in a hidden prompt. The token and owner password stay on the deployment machine. Keep secrets out of source control.
3. The launcher creates a public Space named `trace-secure-rag`. Only the files allowlisted in [deploy.py](deploy.py) and the Space configuration are published. The two saved example reports contain synthetic data. The corpus, benchmark rows, local database configuration, model caches and repository history are excluded.
4. The installer configures [two read functions](../datagrip/08_space.sql) in Supabase using the existing verified database connection. The Space calls those functions over HTTPS. A generated secret is stored in Space Secrets and checked against a hash in PostgreSQL. The functions return only the four demo records and the latest aggregate dashboard snapshot. Keep the `secure_rag` schema private. Rerunning the installer rotates the reader key.
5. When the Space reports **RUNNING**, open its URL in a private browser window. Try **What happened in INC-1042?** and confirm a live result with a citation. Try **What happened in INC-9999?** and confirm the absence of matching evidence. The Healthcare tab should show the Supabase run. Demo queries are limited to the synthetic incident collection.

The deployment status is saved under ignored `build/huggingface/status.json`. A successful build and a tested browser query are separate checks. A local test alone cannot verify public access.
