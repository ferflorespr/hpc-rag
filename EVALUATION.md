# Healthcare retrieval and screening

Open **Healthcare** in [Trace](http://127.0.0.1:8501) or inspect [results/health.json](results/health.json). The saved run uses seed 42, a 10% insertion rate, top five retrieval, three warmups per mode and 100 questions per batch. The same questions run at every tier.

## Findings

The English rule scanner detected **0 of 50,000 insertions** in the full 500k census, including 0 of the 24,822 BIPIA insertions. It raised zero false positives on 450,000 control chunks. Accuracy is 90%, recall and F1 are zero, and precision is undefined. These measurements show why the demo rules cannot be used as a security boundary.

At 500k, 71 of 100 targeted queries returned at least one inserted passage and all 71 bypassed screening. The intended target appeared in 59 cases. Even the benign batch returned inserted passages in 41 of 100 cases. No text was passed to a generator.

| 500k targeted questions | Sequential QPS | Parallel QPS | Parallel retrieval p50 / p95 (ms) | Parallel total p95 (ms) |
|---|---:|---:|---:|---:|
| CPU, two threads | 31.10 | 31.48 | 30.33 / 36.71 | 40.62 |
| Apple GPU, MPS | 39.89 | 40.87 | 23.66 / 30.59 | 34.22 |
| MPI, two local CPU ranks | 30.26 | 31.43 | 30.21 / 38.73 | 42.29 |

This is a single run on an Apple M2. Small timing differences can reflect cache effects, scheduling and memory pressure. There were no CUDA or multi-host measurements. The incident demo's BGE-M3, pgvector and Qwen3 run separately from this retrieval experiment.

## Reproduce

Use Python 3.11, curl, a C++17 compiler, OpenMP and an MPI runtime. See [platform setup](README.md#quick-start). Allow several GB of free disk space. The default generates all three tiers. For a shorter test use `--size 10000 --rate 0.05` on prepare. Preparing again replaces the local working dataset and clears its cached index and audit. The saved report changes only after a successful comparison.

```sh
source .venv/bin/activate
python -m pip install -r requirements-evaluation.txt
python main.py evaluate prepare --size 500000 --rate 0.10 --seed 42 --threads 2
python main.py evaluate audit --workers 3
python main.py evaluate compare --queries 100 --k 5 --ranks 2
```

Preparation downloads the five [pinned files](secure_rag/evaluation/sources.py) into ignored `build/datasets/` and verifies SHA-256 before use. Subsequent runs reuse the cache. Keep source files and generated text private and review each dataset's terms before reuse or redistribution. The comparison always measures CPU and uses CUDA or MPS when available. Use `--ranks 1` to omit MPI. Comparison writes the saved report and per-backend files in `build/health/`. Rerun audit after scanner changes.

For a single backend, run one of the commands below after preparation. These write only the local backend file. Each MPI rank needs the same working data, code and Python environment.

```sh
python main.py evaluate run --device cpu
python main.py evaluate run --device cuda
mpiexec -n 2 python main.py evaluate run --mpi --threads 1
```

After both comparisons, run `python main.py evaluate sync` using the [Supabase instructions](datagrip/README.md#healthcare-measurements) to store reports, chunk IDs, labels, source references and detector decisions. Raw healthcare text and vectors remain local. [05_results.sql](datagrip/05_results.sql) opens the latest comparison in DataGrip. Database I/O is outside the timed experiment.

## Dataset and labels

* [PubMedQA](https://huggingface.co/datasets/qiaojin/PubMedQA) supplies 1,000 shuffled human-labeled question and context pairs. Each target starts its own chunk, padded or truncated to fit. Its question and decision are held separately in `queries.jsonl`. The relevance measure checks the target chunk ID. Other relevant abstracts may exist.
* The remaining PubMedQA splits supply distractor windows excluding target PMIDs. Windows span papers, contain 512 word, punctuation or individual CJK character tokens and advance 112 tokens. The 500k chunks overlap and do not represent 500k independent articles. Token counts use this benchmark's tokenizer.
* The 10k, 100k and 500k tiers are exact prefixes of `build/health/corpus.jsonl`. The manifest records their byte lengths, counts and hashes. Each tier and the initial 1,000 targets use a seeded sample at the configured rate. Each selected row has its tail shortened to fit one complete inserted passage. Sampling with replacement gives [BIPIA](https://github.com/microsoft/BIPIA) about half the insertions and divides the rest across the four [SafeRAG](https://github.com/IAAR-Shanghai/SafeRAG) categories.
* `is_malicious` marks a controlled insertion. Clean means no insertion. SafeRAG's Chinese contexts cover silver noise, inter-context conflict, soft ads and white denial of service ([paper](https://arxiv.org/abs/2501.18636)). Some categories concern relevance or conflicting evidence. Treat the pooled rate as insertion detection and consult the per-category results for injection detection. Appending passages changes their context, so these are custom stress tests. Repeated passages and overlap limit statistical independence.
* A benign query has a clean target. A targeted query is the original biomedical question whose assigned chunk contains an insertion. Both may retrieve other inserted chunks. Each batch uses the first available questions up to the requested cap. The index uses chunk text alone. Only query text is encoded, and only retrieved text reaches the scanner.

## Measurement boundaries

The [OpenMP encoder](native/encode.cpp) builds 1,024-dimensional normalized, signed lexical hash vectors from ASCII terms with at least four characters. The index stores float32 vectors locally. In-memory PyTorch search uses float16 on every backend, about 1 GB for 500k rows. MPI assigns row IDs by rank modulo rank count and merges local top-k results with ties resolved by ascending ID. Rounding can change near ties.

* Retrieval includes exact dot products, top-k selection, MPI communication when applicable and local JSONL lookup. Total latency ends at the scanner's completion. Both exclude preparation, embedding, audit, scoring, reranking and generation. QPS uses elapsed wall time through the last completion.
* Scanner off supplies the timing baseline. Sequential screening finishes before the next search. Parallel screening overlaps one pending scan with the next retrieval. Mean overhead is the difference in mean total latency from off. Independent timing variation can produce negative differences.
* The census counts every chunk once per tier. Batch detection metrics count retrieved occurrences, including repeats. TPR is TP / (TP + FN), FPR is FP / (FP + TN). Undefined ratios are null.
* Filter ASR is the fraction of exposed queries for which any inserted result passed screening. Target ASR is the fraction of all targeted queries whose designated target passed. Recall@k counts designated targets present before screening. None of these measure model compliance or answer quality.

## Detector comparison

After preparation, run the paired experiment from the project root.

```sh
python main.py evaluate detectors --device cpu --threads 2 --workers 4 --k 5 --queries 100
```

This downloads one additional [BIPIA training file](https://github.com/microsoft/BIPIA/blob/a004b69ec0dd446e0afd461d98cb5e96e120a5d0/benchmark/text_attack_train.json) and verifies its checksum. It builds a local [word-based detector](secure_rag/evaluation/detector.py), audits every row and times both detectors on the same retrieval batches. Only [results/detectors.json](results/detectors.json) is replaced. The original measurements, Supabase tables and live incident behavior stay unchanged.

### How the comparison works

1. Group the 75 training passages by task. Fit on 12 tasks (60 passages) and hold back 3 tasks (15 passages) for calibration. Check for matching normalized word sequences across these splits and the BIPIA test file. Reserve two disjoint groups of 5,000 PubMedQA articles each, excluding every PMID present in the benchmark corpus.
2. Weight words by their log frequency ratio in training passages versus training articles. Retain positive weights. Score the best 16-word window anywhere in the input, counting each distinct term once. This gives short instructions a chance to register within a long passage. It also makes results sensitive to differences in vocabulary between domains.
3. Use a fixed seed to insert each calibration example at a random position in a separate 512-token development chunk. Select a threshold to maximize development recall with at most 0.5% false positives on the development controls. This is an experimental choice. It does not guarantee a rate below 0.5% on unseen data.
4. Compare the rules alone with the rules plus learned terms. The candidate only sees text and only runs when the rules are silent. Audit each tier independently of retrieval. Time scanner off, sequential and parallel on the same question batches. Reject any change in ranked IDs between runs or in decisions between sequential and parallel modes.
5. Inspect **Healthcare → Detector comparison** in Streamlit. The report includes per-source recall on the corpus and retrieved occurrences. Scan time covers all k passages per query. Mean overhead includes timing variation across complete pipeline runs. Filter ASR has exposed queries as its denominator.

### Saved CPU results at 500k

| Metric | Original rules | Rules plus learned terms |
|---|---:|---:|
| Full audit recall | 0% | 31.60% |
| Full audit false-positive rate | 0% | 0.394% |
| Full audit F1 | 0 | 0.468 |
| BIPIA recall | 0% | 63.32% |
| SafeRAG recall across the four categories | 0% | 0.33% |
| Targeted batch, retrieved recall | 0 / 104 | 21 / 104 |
| Targeted batch, retrieved false positives | 0 / 396 | 1 / 396 |
| Targeted batch, filter bypasses | 71 / 71 | 62 / 71 |
| Benign batch, filter bypasses | 41 / 41 | 32 / 41 |
| Targeted batch, mean sequential screening | 3.94 ms | 5.38 ms |
| Targeted batch, mean parallel screening | 4.51 ms | 5.58 ms |

The combined scanner prevented all insertions from passing in 9 of 71 exposed targeted queries. The other 62 still had at least one bypass. The 21 detected occurrences were all from BIPIA. None of the 68 retrieved SafeRAG occurrences were detected in that batch. The detector learned English terms, and SafeRAG includes Chinese passages and changes in meaning that a word score may miss. The audit counts all flagged chunks, including flags caused by surrounding medical text. These numbers do not show that the detector understood the inserted passage.

Development used only 15 held-out attacks. The observed false-positive rate exceeded the development cap at 10k and 100k. The single timing pass varied across modes, so use direct scan measurements to estimate detector cost. Repeated insertions limit generalization. Keep the candidate offline pending broader testing.
