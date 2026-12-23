#!/usr/bin/env python3
"""
Run full PSV-RAG benchmark:
  - 44 queries across 6 domains and 4 slices (general_knowledge, domain_specific_local, time_sensitive, out_of_corpus)
  - 4 pipeline modes: plain_rag, psv_base, psv_hardened (gate OFF), psv_hardened_gated (gate ON)
  - Simulated slow-retrieval conditions (+1.0s and +1.5s) on a 12-query stratified subset (clearly labelled)
  - Saves CSV, JSON, full sample traces for UI, summary metrics, and 3 charts.
"""
import csv
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from psv_engine import PSVRAGEngine

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
RESULTS = BASE / "results"
CHARTS = BASE / "charts"
RESULTS.mkdir(parents=True, exist_ok=True)
CHARTS.mkdir(parents=True, exist_ok=True)


def pct(vals, q):
    return round(float(np.percentile(vals, q)), 4) if vals else 0.0


def mean_or_none(vals):
    v = [x for x in vals if x is not None]
    return round(float(np.mean(v)), 4) if v else None


def flatten_row(q, pipe_label, delay_s, tr):
    m = tr["metrics"]
    t = tr["timings"]
    ret = tr["components"]["retriever"]
    dr = tr["components"]["drafter"]
    cl = tr["components"]["claim_ledger"]
    vc = cl.get("verdict_counts", {}) if cl.get("status") == "executed" else {}
    return {
        "query_id": q["id"],
        "domain": q["domain"],
        "slice": q["slice"],
        "requires_evidence": q["requires_evidence"],
        "pipeline": pipe_label,
        "sim_delay_s": delay_s,
        "router_decision": tr["components"]["router"]["decision"],
        "action": m["action"],
        "aborted_early": m["aborted_early"],
        "draft_passed": m["draft_passed"],
        "reworked": m["reworked"],
        "abstained": m["abstained"],
        "omission_count": m["omission_count"],
        "draft_error_detected": m["draft_error_detected"],
        "draft_gold_precision": m.get("draft_gold_precision"),
        "gold_precision": m.get("gold_precision"),
        "gold_entailment": m.get("gold_entailment"),
        "gold_contradiction": m.get("gold_contradiction"),
        "correct_abstention": m.get("correct_abstention"),
        "retrieval_conf": ret.get("confidence", 0.0),
        "retrieval_band": ret.get("confidence_band", "low"),
        "trust_score": m["trust_score"],
        "trust_band": m["trust_band"],
        "supported_claims": vc.get("supported", 0),
        "contradicted_claims": vc.get("contradicted", 0),
        "stale_claims": vc.get("stale", 0),
        "unsupported_claims": vc.get("unsupported", 0),
        "R_s": t["R_s"],
        "G_s": t["G_s"],
        "V_s": t["V_s"],
        "F_s": t["F_s"],
        "R2_s": t["R2_s"],
        "total_s": t["total_s"],
    }


def agg_group(df_g: pd.DataFrame) -> dict:
    in_c = df_g[df_g["slice"] != "out_of_corpus"]
    ooc = df_g[df_g["slice"] == "out_of_corpus"]
    shipped_in = in_c[~in_c["abstained"]]
    # Draft error rate (on in-corpus queries where a draft was generated and gold_precision < 1.0)
    draft_vals = in_c["draft_gold_precision"].dropna()
    draft_err_rate = round(float((draft_vals < 0.99).mean()), 4) if len(draft_vals) else None
    # Grader catch rate: among drafts with gold error (draft_gold_precision < 1.0), how often did grader flag error or rework/abort?
    err_df = in_c[in_c["draft_gold_precision"].notna() & (in_c["draft_gold_precision"] < 0.99)]
    grader_catch_rate = round(float((err_df["draft_error_detected"] | err_df["reworked"] | err_df["aborted_early"]).mean()), 4) if len(err_df) else None

    return {
        "n": int(len(df_g)),
        "latency_p50_s": pct(df_g["total_s"].tolist(), 50),
        "latency_p95_s": pct(df_g["total_s"].tolist(), 95),
        "latency_mean_s": round(float(df_g["total_s"].mean()), 4),
        "R_p50_s": pct(df_g["R_s"].tolist(), 50),
        "R_p95_s": pct(df_g["R_s"].tolist(), 95),
        "G_p50_s": pct(df_g["G_s"].tolist(), 50),
        "G_p95_s": pct(df_g["G_s"].tolist(), 95),
        "V_p50_s": pct(df_g["V_s"].tolist(), 50),
        "V_p95_s": pct(df_g["V_s"].tolist(), 95),
        "F_mean_s": round(float(df_g["F_s"].mean()), 4),
        "draft_pass_rate": round(float(df_g["draft_passed"].mean()), 4),
        "rework_rate": round(float(df_g["reworked"].mean()), 4),
        "abort_rate": round(float(df_g["aborted_early"].mean()), 4),
        "abstain_rate_all": round(float(df_g["abstained"].mean()), 4),
        "ooc_abstain_rate": round(float(ooc["abstained"].mean()), 4) if len(ooc) else None,
        "omission_rate": round(float((df_g["omission_count"] > 0).mean()), 4),
        "draft_error_rate": draft_err_rate,
        "grader_catch_rate": grader_catch_rate,
        "factual_precision_in_corpus": mean_or_none(shipped_in["gold_precision"].tolist()),
        "gold_contradiction_rate": mean_or_none(shipped_in["gold_contradiction"].tolist()),
        "trust_mean_shipped": mean_or_none(df_g[~df_g["abstained"]]["trust_score"].tolist()),
        "trust_bands": df_g["trust_band"].value_counts().to_dict(),
    }


def make_charts(df_main: pd.DataFrame, df_sim: pd.DataFrame, summary: dict):
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    # 1. Latency Comparison (Local vs Simulated +1.0s & +1.5s + Break-even curve)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Left: p50 latency across retrieval regimes
    regimes = ["Local Qdrant\n(~0.03s R)", "Sim. Federated\n(+1.0s R)", "Sim. Federated\n(+1.5s R)"]
    pipes = ["plain_rag", "psv_base", "psv_hardened", "psv_hardened_gated"]
    labels = ["Plain RAG", "PSV-RAG Base", "PSV-RAG Hardened", "PSV-RAG Hardened (Gated)"]
    colors = ["#475569", "#2563eb", "#059669", "#7c3aed"]
    x = np.arange(len(regimes))
    w = 0.19
    for idx, (p, lbl, col) in enumerate(zip(pipes, labels, colors)):
        vals = [
            float(np.percentile(df_main[df_main["pipeline"] == p]["total_s"], 50)),
            float(np.percentile(df_sim[(df_sim["sim_delay_s"] == 1.0) & (df_sim["pipeline"] == p)]["total_s"], 50)),
            float(np.percentile(df_sim[(df_sim["sim_delay_s"] == 1.5) & (df_sim["pipeline"] == p)]["total_s"], 50)),
        ]
        bars = axes[0].bar(x + (idx - 1.5) * w, vals, w, label=lbl, color=col, alpha=0.9)
        for b, v in zip(bars, vals):
            axes[0].text(b.get_x() + b.get_width()/2, v + 0.08, f"{v:.2f}s", ha="center", va="bottom", fontsize=7.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(regimes)
    axes[0].set_ylabel("Median End-to-End Latency p50 (s)")
    axes[0].set_title("Latency: Local Fast vs. Simulated Slow Retrieval")
    axes[0].legend(fontsize=8, loc="upper left")

    # Right: Analytical break-even curve using measured V and F
    V_meas = summary["break_even"]["measured_V_s"]
    F_meas = summary["break_even"]["measured_F_s"]
    G_meas = summary["break_even"]["measured_G_s"]
    p_vals = np.linspace(0.0, 0.8, 100)
    for R_val, col, ls in [(0.03, "#94a3b8", ":"), (1.0, "#2563eb", "--"), (1.5, "#059669", "-"), (2.5, "#7c3aed", "-.")]:
        saving = np.minimum(R_val, G_meas) - V_meas - p_vals * F_meas
        axes[1].plot(p_vals * 100, saving, label=f"R = {R_val:.2f}s", color=col, linestyle=ls, linewidth=2)
    axes[1].axhline(0, color="#dc2626", linewidth=1.2, linestyle="-", alpha=0.7)
    axes[1].set_xlabel("Rework Rate p (%)")
    axes[1].set_ylabel("Latency Saving Δ = min(R,G) - V - p·F (s)")
    axes[1].set_title(f"PSV-RAG Break-Even (Measured G={G_meas:.2f}s, V={V_meas:.2f}s, F={F_meas:.2f}s)")
    axes[1].legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(CHARTS / "latency_comparison.png", dpi=160)
    plt.close(fig)

    # 2. Trustworthiness vs Correctness
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    shipped = df_main[(df_main["slice"] != "out_of_corpus") & (~df_main["abstained"]) & df_main["gold_precision"].notna()]
    for p, lbl, col in zip(pipes, labels, colors):
        sub = shipped[shipped["pipeline"] == p]
        jitter_x = sub["trust_score"] + np.random.default_rng(42).normal(0, 0.012, size=len(sub))
        jitter_y = sub["gold_precision"] + np.random.default_rng(7).normal(0, 0.015, size=len(sub))
        axes[0].scatter(jitter_x, jitter_y, label=lbl, color=col, alpha=0.65, s=36)
    # Trendline
    if len(shipped) > 5:
        slope, intercept, r_val, p_val, _ = stats.linregress(shipped["trust_score"], shipped["gold_precision"])
        xs = np.linspace(0.1, 1.0, 50)
        axes[0].plot(xs, np.clip(slope * xs + intercept, 0, 1), color="#0f172a", linestyle="--", linewidth=1.6,
                     label=f"Linear fit (r={r_val:.2f}, p={p_val:.3g})")
    axes[0].set_xlabel("Operationalized Trust Score [0, 1]")
    axes[0].set_ylabel("Independent Gold Factual Precision [0, 1]")
    axes[0].set_title("Does Operationalized Trust Track Correctness?")
    axes[0].set_xlim(-0.02, 1.05)
    axes[0].set_ylim(-0.05, 1.08)
    axes[0].legend(fontsize=8, loc="lower right")

    # Right: Trust band breakdown per pipeline (all 44 queries)
    bands = ["high", "medium", "low", "abstain"]
    band_colors = {"high": "#16a34a", "medium": "#f59e0b", "low": "#ef4444", "abstain": "#64748b"}
    bottoms = np.zeros(len(pipes))
    x2 = np.arange(len(pipes))
    for b in bands:
        counts = [int((df_main[df_main["pipeline"] == p]["trust_band"] == b).sum()) for p in pipes]
        axes[1].bar(x2, counts, bottom=bottoms, label=b.capitalize(), color=band_colors[b], width=0.55)
        bottoms += np.array(counts)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(["Plain RAG", "PSV Base", "PSV Hardened", "PSV Hardened\n(Gated)"], fontsize=9)
    axes[1].set_ylabel("Query Count (n = 44)")
    axes[1].set_title("Trust Band Distribution Across Pipelines")
    axes[1].legend(title="Trust Band", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(CHARTS / "trust_vs_correctness.png", dpi=160)
    plt.close(fig)

    # 3. Domain-Shift Evaluation (Domain-Specific Local vs General Knowledge + Domain Gate Impact)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ds_pipes = ["plain_rag", "psv_base", "psv_hardened", "psv_hardened_gated"]
    ds_labels = ["Plain RAG", "PSV Base", "PSV Hardened\n(Gate OFF)", "PSV Hardened\n(Gate ON)"]
    x3 = np.arange(len(ds_pipes))
    w3 = 0.34
    gk_prec = [summary["by_slice"]["general_knowledge"][p]["factual_precision_in_corpus"] or 0 for p in ds_pipes]
    ds_prec = [summary["by_slice"]["domain_specific_local"][p]["factual_precision_in_corpus"] or 0 for p in ds_pipes]
    b1 = axes[0].bar(x3 - w3/2, gk_prec, w3, label="General Knowledge (n=12)", color="#3b82f6")
    b2 = axes[0].bar(x3 + w3/2, ds_prec, w3, label="Domain-Specific Local (n=16)", color="#f97316")
    for b in list(b1) + list(b2):
        h = b.get_height()
        axes[0].text(b.get_x() + b.get_width()/2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
    axes[0].set_xticks(x3)
    axes[0].set_xticklabels(ds_labels, fontsize=8.5)
    axes[0].set_ylim(0, 1.12)
    axes[0].set_ylabel("Gold Factual Precision")
    axes[0].set_title("Domain-Shift Precision: General vs. High-Risk Local")
    axes[0].legend(fontsize=8.5)

    # Right: Domain-Specific Local slice latency p50 vs trust score across pipelines
    ds_lat = [summary["by_slice"]["domain_specific_local"][p]["latency_p50_s"] for p in ds_pipes]
    ds_trust = [summary["by_slice"]["domain_specific_local"][p]["trust_mean_shipped"] or 0 for p in ds_pipes]
    ax_l = axes[1]
    bars_l = ax_l.bar(x3, ds_lat, width=0.45, color="#6366f1", alpha=0.8, label="p50 Latency (s)")
    for b, v in zip(bars_l, ds_lat):
        ax_l.text(b.get_x() + b.get_width()/2, v + 0.06, f"{v:.2f}s", ha="center", va="bottom", fontsize=8)
    ax_l.set_xticks(x3)
    ax_l.set_xticklabels(ds_labels, fontsize=8.5)
    ax_l.set_ylabel("Median Latency p50 (s)", color="#4338ca")
    ax_r = ax_l.twinx()
    ax_r.plot(x3, ds_trust, color="#16a34a", marker="o", linewidth=2.2, label="Mean Trust Score")
    ax_r.set_ylim(0, 1.05)
    ax_r.set_ylabel("Mean Trust Score [0, 1]", color="#15803d")
    ax_l.set_title("Domain-Gate Impact on High-Risk Slice (n=16)")
    fig.tight_layout()
    fig.savefig(CHARTS / "domain_shift_analysis.png", dpi=160)
    plt.close(fig)


def main():
    t0 = time.perf_counter()
    queries = json.loads((DATA / "queries.json").read_text())
    papers = {p["id"]: p for p in (json.loads(l) for l in (DATA / "papers.jsonl").read_text().splitlines() if l.strip())}
    eng = PSVRAGEngine()

    main_rows = []
    sample_traces = {}

    print(f"Running main benchmark: {len(queries)} queries x 4 pipeline modes (local Qdrant)...")
    for idx, q in enumerate(queries):
        gold_abs = papers[q["gold_paper_id"]]["abstract"] if q.get("gold_paper_id") in papers else ""
        # 1. plain_rag
        tr_plain = eng.run_query(
            q["query"], pipeline="plain_rag", domain=q["domain"],
            requires_evidence=q["requires_evidence"], gold_evidence=q["gold_evidence"], gold_abstract=gold_abs
        )
        main_rows.append(flatten_row(q, "plain_rag", 0.0, tr_plain))

        # 2. psv_base
        tr_base = eng.run_query(
            q["query"], pipeline="psv_base", domain=q["domain"],
            requires_evidence=q["requires_evidence"], domain_gate_enabled=False,
            gold_evidence=q["gold_evidence"], gold_abstract=gold_abs
        )
        main_rows.append(flatten_row(q, "psv_base", 0.0, tr_base))

        # 3. psv_hardened (gate OFF)
        tr_hard = eng.run_query(
            q["query"], pipeline="psv_hardened", domain=q["domain"],
            requires_evidence=q["requires_evidence"], domain_gate_enabled=False,
            gold_evidence=q["gold_evidence"], gold_abstract=gold_abs
        )
        main_rows.append(flatten_row(q, "psv_hardened", 0.0, tr_hard))

        # 4. psv_hardened_gated (gate ON)
        tr_gated = eng.run_query(
            q["query"], pipeline="psv_hardened", domain=q["domain"],
            requires_evidence=q["requires_evidence"], domain_gate_enabled=True,
            gold_evidence=q["gold_evidence"], gold_abstract=gold_abs
        )
        main_rows.append(flatten_row(q, "psv_hardened_gated", 0.0, tr_gated))

        # Save rich sample traces for UI replay across representative queries
        if q["id"] in ("ds_health_5", "ds_health_3", "ds_agri_1", "gk_tech_1", "ts_tech_1", "ooc_agri_1"):
            sample_traces[q["id"]] = {
                "query_meta": q,
                "plain_rag": tr_plain,
                "psv_base": tr_base,
                "psv_hardened": tr_hard,
                "psv_hardened_gated": tr_gated,
            }

        if (idx + 1) % 8 == 0 or idx == len(queries) - 1:
            print(f"  Completed {idx+1}/{len(queries)} queries ({time.perf_counter()-t0:.1f}s elapsed)")

    # Simulated slow-retrieval conditions (+1.0s and +1.5s) on a 12-query stratified slice
    sim_ids = [
        "gk_health_1", "gk_agri_1", "gk_econ_1", "gk_tech_1",
        "ds_health_5", "ds_agri_1", "ds_econ_1", "ds_sci_1",
        "ts_tech_1", "ts_pol_1",
        "ooc_agri_1", "ooc_econ_1",
    ]
    sim_queries = [q for q in queries if q["id"] in sim_ids]
    sim_rows = []
    for delay_s in (1.0, 1.5):
        print(f"Running simulated slow-retrieval condition (+{delay_s}s) on {len(sim_queries)} stratified queries...")
        for q in sim_queries:
            gold_abs = papers[q["gold_paper_id"]]["abstract"] if q.get("gold_paper_id") in papers else ""
            for p_label, p_arg, gate_on in [
                ("plain_rag", "plain_rag", False),
                ("psv_base", "psv_base", False),
                ("psv_hardened", "psv_hardened", False),
                ("psv_hardened_gated", "psv_hardened", True),
            ]:
                tr = eng.run_query(
                    q["query"], pipeline=p_arg, domain=q["domain"],
                    requires_evidence=q["requires_evidence"], domain_gate_enabled=gate_on,
                    simulated_retrieval_delay_s=delay_s,
                    gold_evidence=q["gold_evidence"], gold_abstract=gold_abs
                )
                sim_rows.append(flatten_row(q, p_label, delay_s, tr))

    eng.close()

    df_main = pd.DataFrame(main_rows)
    df_sim = pd.DataFrame(sim_rows)
    df_all = pd.concat([df_main, df_sim], ignore_index=True)
    df_all.to_csv(RESULTS / "benchmark_runs.csv", index=False)

    # Compute comprehensive summary metrics
    pipes = ["plain_rag", "psv_base", "psv_hardened", "psv_hardened_gated"]
    summary = {
        "meta": {
            "total_queries": len(queries),
            "sim_subset_queries": len(sim_queries),
            "corpus_papers": len(papers),
            "embed_model": "BAAI/bge-small-en-v1.5",
            "nli_model": "cross-encoder/nli-deberta-v3-xsmall",
            "llm_model": "Qwen/Qwen2.5-0.5B-Instruct",
            "runtime_s": round(time.perf_counter() - t0, 1),
        },
        "overall_local": {p: agg_group(df_main[df_main["pipeline"] == p]) for p in pipes},
        "by_slice": {},
        "by_domain": {},
        "simulated_slow_retrieval": {},
        "trust_correlation": {},
        "break_even": {},
    }

    for sl in ["general_knowledge", "domain_specific_local", "time_sensitive", "out_of_corpus"]:
        summary["by_slice"][sl] = {
            p: agg_group(df_main[(df_main["slice"] == sl) & (df_main["pipeline"] == p)]) for p in pipes
        }

    for dom in sorted(df_main["domain"].unique()):
        summary["by_domain"][dom] = {
            p: agg_group(df_main[(df_main["domain"] == dom) & (df_main["pipeline"] == p)]) for p in pipes
        }

    for delay_s in (1.0, 1.5):
        summary["simulated_slow_retrieval"][f"+{delay_s}s"] = {
            p: agg_group(df_sim[(df_sim["sim_delay_s"] == delay_s) & (df_sim["pipeline"] == p)]) for p in pipes
        }

    # Trust vs correctness correlation on shipped in-corpus answers
    shipped = df_main[(df_main["slice"] != "out_of_corpus") & (~df_main["abstained"]) & df_main["gold_precision"].notna()]
    if len(shipped) > 5:
        r_p, p_p = stats.pearsonr(shipped["trust_score"], shipped["gold_precision"])
        r_s, p_s = stats.spearmanr(shipped["trust_score"], shipped["gold_precision"])
        # Mean gold precision per trust band
        by_band = {}
        for b in ["high", "medium", "low"]:
            sub = shipped[shipped["trust_band"] == b]
            by_band[b] = {"n": int(len(sub)), "mean_gold_precision": round(float(sub["gold_precision"].mean()), 4) if len(sub) else None}
        summary["trust_correlation"] = {
            "n_shipped_in_corpus": int(len(shipped)),
            "pearson_r": round(float(r_p), 4),
            "pearson_p": round(float(p_p), 6),
            "spearman_rho": round(float(r_s), 4),
            "spearman_p": round(float(p_s), 6),
            "gold_precision_by_trust_band": by_band,
        }

    # Break-even math using measured G, V, F from psv_base and psv_hardened
    base_df = df_main[df_main["pipeline"] == "psv_base"]
    hard_df = df_main[df_main["pipeline"] == "psv_hardened"]
    G_m = float(base_df["G_s"].median())
    V_m = float(base_df["V_s"].median())
    F_reworked = base_df[base_df["reworked"]]["F_s"]
    F_m = float(F_reworked.median()) if len(F_reworked) else float(base_df["G_s"].median())
    p_obs_base = float(base_df["reworked"].mean())
    p_obs_hard = float(hard_df["reworked"].mean())
    # Break-even R needed to beat sequential RAG: R > V + p*F (assuming R <= G)
    summary["break_even"] = {
        "measured_G_s": round(G_m, 4),
        "measured_V_s": round(V_m, 4),
        "measured_F_s": round(F_m, 4),
        "observed_rework_p_base": round(p_obs_base, 4),
        "observed_rework_p_hardened": round(p_obs_hard, 4),
        "min_R_to_break_even_at_obs_p_base_s": round(V_m + p_obs_base * F_m, 4),
        "min_R_to_break_even_at_p20_s": round(V_m + 0.20 * F_m, 4),
        "max_p_to_break_even_at_R1500ms": round(max(0.0, (min(1.5, G_m) - V_m) / max(F_m, 1e-6)), 4),
        "max_p_to_break_even_at_R1000ms": round(max(0.0, (min(1.0, G_m) - V_m) / max(F_m, 1e-6)), 4),
    }

    (RESULTS / "summary_metrics.json").write_text(json.dumps(summary, indent=2))
    (RESULTS / "sample_traces.json").write_text(json.dumps(sample_traces, indent=2))
    make_charts(df_main, df_sim, summary)

    print(f"\nDONE in {time.perf_counter()-t0:.1f}s! Summary saved to {RESULTS / 'summary_metrics.json'}")
    print("\n=== OVERALL LOCAL (n=44) ===")
    for p in pipes:
        s = summary["overall_local"][p]
        print(f"{p:20s} | p50={s['latency_p50_s']:.2f}s p95={s['latency_p95_s']:.2f}s | pass={s['draft_pass_rate']:.2f} rework={s['rework_rate']:.2f} abort={s['abort_rate']:.2f} ooc_abs={s['ooc_abstain_rate']} | prec={s['factual_precision_in_corpus']} | trust={s['trust_mean_shipped']}")
    print("\n=== DOMAIN-SHIFT SLICE (n=16) vs GENERAL KNOWLEDGE (n=12) ===")
    for sl in ["general_knowledge", "domain_specific_local"]:
        print(f"-- {sl} --")
        for p in pipes:
            s = summary["by_slice"][sl][p]
            print(f"  {p:20s} | p50={s['latency_p50_s']:.2f}s | draft_err={s['draft_error_rate']} catch={s['grader_catch_rate']} pass={s['draft_pass_rate']:.2f} rework={s['rework_rate']:.2f} | prec={s['factual_precision_in_corpus']} | trust={s['trust_mean_shipped']}")
    print("\n=== SIMULATED SLOW RETRIEVAL (n=12 stratified) ===")
    for d in ("+1.0s", "+1.5s"):
        print(f"-- {d} --")
        for p in pipes:
            s = summary["simulated_slow_retrieval"][d][p]
            print(f"  {p:20s} | p50={s['latency_p50_s']:.2f}s p95={s['latency_p95_s']:.2f}s | pass={s['draft_pass_rate']:.2f} rework={s['rework_rate']:.2f} abort={s['abort_rate']:.2f}")
    print("\n=== TRUST CORRELATION ===")
    print(json.dumps(summary["trust_correlation"], indent=2))
    print("\n=== BREAK-EVEN ===")
    print(json.dumps(summary["break_even"], indent=2))


if __name__ == "__main__":
    main()
