FROM ollama/ollama:0.40.8 AS models
ENV OLLAMA_HOST=127.0.0.1:11439 OLLAMA_NO_CLOUD=1 OLLAMA_MODELS=/models
RUN set -eu; ollama serve >/tmp/ollama.log 2>&1 & pid=$!; \
    for i in $(seq 1 40); do ollama list >/dev/null 2>&1 && break; sleep 1; done; \
    ollama pull bge-m3:567m >/tmp/embedding.log 2>&1 || (tail -c 500 /tmp/embedding.log && exit 1); \
    ollama pull qwen3:0.6b >/tmp/chat.log 2>&1 || (tail -c 500 /tmp/chat.log && exit 1); \
    kill "$pid"; \
    cd /models/blobs; for hash in \
      daec91ffb5dd0c27411bd71f29932917c49cf529a641d0168496c3a501e3062c \
      7f4030143c1c477224c5434f8272c662a8b042079a0a584f0a27a1684fe2e1fa; do \
        echo "$hash  sha256-$hash" | sha256sum -c -; done; \
    mkdir -p /cpu; cp -a /usr/lib/ollama/*.so* /cpu/

FROM python:3.11-slim-trixie
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && useradd -m -u 1000 app
COPY --from=models /bin/ollama /usr/bin/ollama
COPY --from=models /cpu/ /usr/lib/ollama/
WORKDIR /home/app/trace
COPY requirements*.txt ./
RUN pip install --no-cache-dir -r requirements-viewer.txt
COPY --from=models --chown=1000:1000 /models /home/app/models
COPY --chown=1000:1000 . .
USER app
ENV HOME=/home/app PYTHONPATH=/home/app/trace TRACE_HOSTED=1 \
    OLLAMA_HOST=127.0.0.1:11439 OLLAMA_NO_CLOUD=1 OLLAMA_MODELS=/home/app/models \
    OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=2 OLLAMA_KEEP_ALIVE=20m
EXPOSE 7860
CMD ["sh", "start.sh"]
