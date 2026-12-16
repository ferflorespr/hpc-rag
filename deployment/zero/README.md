---
title: Trace Secure RAG
emoji: 🔎
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 6.33.1
app_file: app.py
python_version: "3.11"
models:
  - Qwen/Qwen3-0.6B
  - BAAI/bge-m3
---

# Trace · Secure RAG

Ask about a synthetic incident. Try “What happened in INC-1042?” or “When did the gateway quarantine the message?”

The Space runs BGE-M3 and Qwen3 0.6B on ZeroGPU. Supabase performs vector and keyword retrieval. Python filters the evidence and validates the citations. A single exact ID match can return a cited quote. The Healthcare tab reads aggregate experimental results separately.

Do not enter personal information or confidential material. Queries run on shared compute. Supabase receives search terms and a query vector. GPU availability and daily usage quotas vary.
