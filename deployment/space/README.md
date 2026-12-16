---
title: Trace Secure RAG
emoji: 🔎
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
startup_duration_timeout: 30m
models:
  - Qwen/Qwen3-0.6B
  - BAAI/bge-m3
---

# Trace · Secure RAG

Try “What happened in INC-1042?” and select **Run query**. The Space hosts BGE-M3 embeddings, Qwen3 0.6B ranking and answer generation. Supabase provides hybrid retrieval over four synthetic incident records. The app checks the citations and can quote a single exact match directly.

Questions run on this public Space. Search terms and vectors go to Supabase. Please use synthetic questions only. Healthcare measurements and the recorded benchmarks are separate experiments.
