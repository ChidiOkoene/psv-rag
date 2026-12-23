# PSV-RAG Prototype — Experimental Results

**Date:** December 23, 2026  
**Corpus:** 50 openly available research papers across 6 domains (21/50 with full-text excerpts from Europe PMC; remainder arXiv abstracts), chunked into 268 passages in local embedded Qdrant (`psv_rag_papers`).  
**Models (CPU-only, 8 cores):**
- Embeddings: `BAAI/bge-small-en-v1.5` (384-dim cosine, 36/36 = **100.0% Recall@4** on in-corpus queries)
- NLI / Entailment Grader: `cross-encoder/nli-deberta-v3-xsmall`
- Generator (Drafter & Writer): `Qwen/Qwen2.5-0.5B-Instruct` (pluggable OpenAI-compatible API supported via env vars)

---

## 1. Corpus Composition (50 Papers)

| Domain | Papers | Sources |
| --- | ---: | --- |
| `agriculture_veterinary` | 9 | Europe PMC / arXiv |
| `economics` | 8 | Europe PMC / arXiv |
| `health_medicine` | 9 | Europe PMC / arXiv |
| `politics_policy` | 8 | Europe PMC / arXiv |
| `science` | 8 | Europe PMC / arXiv |
| `technology` | 8 | Europe PMC / arXiv |
| **Total** | **50** | **21 with full text + abstracts; 29 abstracts** |

---

## 2. Overall Results — Local Qdrant (n = 44 Queries)

| Pipeline | p50 Lat. | p95 Lat. | R p50 | G p50 | V p50 | Draft Pass | Rework | Abort | OOC Abstain (n=8) | Gold Precision (in-corpus) | Mean Trust (shipped) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `plain_rag` | 1.80s | 3.19s | 0.012s | 1.54s | 0.000s | 0.0% | 0.0% | 0.0% | 0.0% | **20.8%** | 0.346 |
| `psv_base` | 4.42s | 6.38s | 0.032s | 2.58s | 0.140s | 0.0% | 81.8% | 9.1% | 0.0% | **30.6%** | 0.336 |
| `psv_hardened` | 4.81s | 7.09s | 0.030s | 2.56s | 0.268s | 0.0% | 81.8% | 9.1% | 100.0% | **19.4%** | 0.428 |
| `psv_hardened_gated` | 2.39s | 5.84s | 0.014s | 1.91s | 0.046s | 0.0% | 27.3% | 0.0% | 100.0% | **20.8%** | 0.410 |

---

## 3. Domain-Shift Evaluation & Domain-Gate Ablation

Comparison of the **domain-specific local slice** (n = 16: dosages, trial sites, dates, regional figures, regulations) vs. **general-knowledge slice** (n = 12):

| Slice | Pipeline | p50 Lat. | Draft Error Rate | Grader Catch Rate | Pass Rate | Rework Rate | Gold Precision | Mean Trust |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `general_knowledge` | `plain_rag` | 2.17s | — | — | 0.0% | 0.0% | **12.5%** | 0.379 |
| `general_knowledge` | `psv_base` | 5.25s | 91.7% | 100.0% | 0.0% | 100.0% | **20.8%** | 0.444 |
| `general_knowledge` | `psv_hardened` | 5.81s | 100.0% | 100.0% | 0.0% | 100.0% | **12.5%** | 0.437 |
| `general_knowledge` | `psv_hardened_gated` | 5.15s | 100.0% | 100.0% | 0.0% | 91.7% | **16.7%** | 0.414 |
| `domain_specific_local` | `plain_rag` | 1.64s | — | — | 0.0% | 0.0% | **31.3%** | 0.383 |
| `domain_specific_local` | `psv_base` | 4.63s | 100.0% | 100.0% | 0.0% | 100.0% | **34.4%** | 0.335 |
| `domain_specific_local` | `psv_hardened` | 5.38s | 100.0% | 100.0% | 0.0% | 100.0% | **21.9%** | 0.410 |
| `domain_specific_local` | `psv_hardened_gated` | 2.01s | 100.0% | 100.0% | 0.0% | 6.3% | **28.1%** | 0.377 |

**Key domain-gate finding:** Enabling the domain gate on the high-risk `domain_specific_local` slice (`psv_hardened_gated` vs. `psv_hardened`) cut median latency by **62.6%** (5.38s → 2.01s), reduced rework from **100.0% → 6.3%**, and increased independent gold factual precision by **+6.2 percentage points** (21.9% → 28.1%).

---

## 4. Operationalized Trustworthiness Scale & Correctness Calibration

**Formula (shipped answers):**
```
Trust = clip(0.45 * s_rate + 0.25 * r_conf + 0.15 * agree + 0.15 * (1 - u_rate)
             - 0.50 * c_rate - 0.15 * unsourced_penalty + recheck_bonus, 0, 1)
```
- **Bands:** `high` (≥ 0.72), `medium` (0.45–0.72), `low` (< 0.45), `abstain` (abstained when evidence is required and retrieval confidence is low).
- **Retrieval confidence calibration:** `conf = clip((0.75 * top1 + 0.25 * mean3 - 0.62) / 0.26, 0, 1) * mean_source_trust`, empirically anchored on BGE-small cosine scores (in-corpus top-1: 0.748–0.918; out-of-corpus top-1: 0.497–0.711).

**Does higher trust track correctness?** Across n = 144 shipped in-corpus answers:
- **Pearson r = 0.3717** (p = 0.000004)
- **Spearman ρ = 0.2929** (p = 0.000367)

| Trust Band | Shipped Answers (n) | Mean Independent Gold Factual Precision |
| --- | ---: | ---: |
| `high` | 26 | **59.0%** |
| `medium` | 7 | **52.4%** |
| `low` | 111 | **12.6%** |

On out-of-corpus queries (n = 8), `psv_hardened` and `psv_hardened_gated` achieved **100.0% (8/8) abstention**, vs. **0.0% (0/8)** for both `plain_rag` and `psv_base`.

---

## 5. Simulated Slow Retrieval (+1.0s / +1.5s) & Break-Even Analysis

*(Clearly labelled as simulated federated/API retrieval delay on a 12-query stratified subset)*

| Simulated Condition | Pipeline | p50 Lat. | p95 Lat. | Rework Rate | Abort Rate |
| --- | --- | ---: | ---: | ---: | ---: |
| Simulated +1.0s R | `plain_rag` | 2.58s | 3.53s | 0.0% | 0.0% |
| Simulated +1.0s R | `psv_base` | 4.39s | 5.59s | 83.3% | 8.3% |
| Simulated +1.0s R | `psv_hardened` | 5.12s | 8.05s | 83.3% | 8.3% |
| Simulated +1.0s R | `psv_hardened_gated` | 2.73s | 4.87s | 25.0% | 0.0% |
| Simulated +1.5s R | `plain_rag` | 4.62s | 8.02s | 0.0% | 0.0% |
| Simulated +1.5s R | `psv_base` | 7.12s | 14.66s | 83.3% | 8.3% |
| Simulated +1.5s R | `psv_hardened` | 7.65s | 16.08s | 83.3% | 8.3% |
| Simulated +1.5s R | `psv_hardened_gated` | 5.16s | 10.91s | 25.0% | 0.0% |

**Measured Break-Even Parameters** (`G = 2.58s`, `V = 0.14s`, `F = 1.61s`):
- At a **20% rework rate** (typical of a strong frontier drafter on well-known queries), PSV-RAG beats plain RAG whenever retrieval takes **`R > 0.46s`**.
- At **`R = 1.50s`**, PSV-RAG breaks even up to a rework rate of **`p < 84.3%`** (or **`p < 53.3%`** at `R = 1.00s`).
- At the 0.5B local drafter's observed rework rate (**`p = 81.8%`**), `R > 1.46s` is required just to break even — confirming the article's core warning that high rework turns optimistic drafting into a latency regression unless gated or paired with a stronger drafter.

---

## 6. Per-Domain Breakdown (Local Qdrant)

| Domain | Queries | Plain RAG p50 | Plain RAG Gold Prec. | Hardened (Gated) p50 | Hardened (Gated) Gold Prec. | Hardened Mean Trust |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `agriculture_veterinary` | 7 | 2.38s | 40.0% | 2.01s | 40.0% | 0.264 |
| `economics` | 6 | 1.63s | 0.0% | 2.16s | 0.0% | 0.339 |
| `health_medicine` | 10 | 1.83s | 27.8% | 2.23s | 22.2% | 0.433 |
| `politics_policy` | 7 | 1.51s | 16.7% | 1.42s | 16.7% | 0.415 |
| `science` | 6 | 1.91s | 20.0% | 3.82s | 30.0% | 0.590 |
| `technology` | 8 | 1.95s | 14.3% | 2.58s | 14.3% | 0.395 |

---

## 7. Charts

- `charts/latency_comparison.png`
- `charts/trust_vs_correctness.png`
- `charts/domain_shift_analysis.png`
