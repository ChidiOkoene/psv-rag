# PSV-RAG Prototype

Executable reference prototype for **PSV-RAG (Parallel Speculative Verify RAG)**, built with local Qdrant, 50 mixed-domain open research papers, an operationalized trustworthiness scale, a domain-shift & domain-gate evaluation, and an interactive FastAPI web UI mirroring the hardened 11-component claim-ledger architecture.

## Quick Start

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python src/build_index.py   # builds the local Qdrant index from data/papers.jsonl
```

### 1. Launch the Interactive Web UI (one command)
```bash
./run_ui.sh
```
Then open **http://127.0.0.1:8765** in your browser.
- **Tab 1 — Hardened Pipeline Trace:** Visualizes all 11 components (Query → Router → Drafter & Retriever side-by-side → Claim Extractor & Blind Evidence Extractor → Comparator → Claim Ledger ⇄ Targeted Retriever → Writer → Re-checker → Answer → Monitoring) with real outputs, wall-clock Gantt timeline, skipped-step greying, and step-through replay.
- **Tab 2 — Experiment Results & Charts:** Displays all benchmark tables, domain-shift & domain-gate ablation, simulated slow-retrieval results, trustworthiness calibration, and charts.

### 2. Re-run the Full Benchmark
```bash
cd prototype
python src/run_benchmark.py
```

### 3. Rebuild the 50-Paper Corpus & Qdrant Index
```bash
cd prototype
python src/fetch_corpus.py
python src/fix_corpus.py
python src/build_index.py
```

## Pluggable LLM Backend

By default, the engine runs `Qwen/Qwen2.5-0.5B-Instruct` locally on CPU. To benchmark with a frontier or remote OpenAI-compatible model (e.g., OpenRouter or OpenAI), set environment variables before running:

```bash
export PSV_LLM_API_KEY="your-key"
export PSV_LLM_BASE_URL="https://openrouter.ai/api/v1"
export PSV_LLM_MODEL="openai/gpt-4o-mini"
```
(`OPENROUTER_API_KEY` and `OPENAI_API_KEY` are also auto-detected.)

## Layout

- `src/fetch_corpus.py`, `src/fix_corpus.py` — Fetch 50 open-access papers across 6 domains (Europe PMC + arXiv)
- `src/build_index.py` — Chunk and index papers into local embedded Qdrant (`BAAI/bge-small-en-v1.5`)
- `src/psv_engine.py` — Core engine implementing `plain_rag`, `psv_base`, and `psv_hardened` (all 11 components + trust score)
- `src/run_benchmark.py` — 44-query benchmark, domain-shift & domain-gate evaluation, simulated +1.0s/+1.5s retrieval, charts
- `ui/app.py`, `ui/index.html`, `run_ui.sh` — FastAPI web UI mirroring the hardened architecture diagram
- `data/corpus_manifest.json`, `data/queries.json` — Lightweight manifests (keep raw `papers.jsonl` and `qdrant_db/` out of git)
- `results/` — `benchmark_runs.csv`, `summary_metrics.json`, `sample_traces.json`
- `charts/` — `latency_comparison.png`, `trust_vs_correctness.png`, `domain_shift_analysis.png`
- `screenshots/` — `ui_pipeline_trace.png`, `ui_results_dashboard.png`
- `RESULTS.md` — Full experimental summary and tables
