#!/usr/bin/env python3
"""
generate_final_figures.py
Generates active publication-quality figures according to Section C of the Prompt:
  1. F_A5_attack_sweep (two panels: k=6 and k=1, with theoretical 1-(1-f)^k dashed curves)
  2. F_A9_malicious_participation (P1 malicious participation share, A4/A5/A8 hatched)
  3. F_A6_detection_ablation (two panels: primary and hard datasets, F1 and AUC)
  4. F_A10_canonical_decomposition (from canonical_table_5_9.csv: TPS/shard and TPS ratio)
  5. F_A11_security_p1_attack_success (P1 attack success with 95% CI and seed dots, split by k)
"""

import os
import sys
import hashlib
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# Styling
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.autolayout": True,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--"
})

C_PRIMARY = "#2b5c8f"    # Slate blue
C_SECONDARY = "#d95f02"  # Coral
C_ACCENT = "#7570b3"     # Purple
C_TEAL = "#1b9e77"       # Teal
C_GRAY = "#666666"       # Dark gray
C_RED = "#e41a1c"        # Red

def get_file_sha256(path):
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def save_fig_with_metadata(fig, base_name, source_csv_paths):
    # Compute combined CSV SHA-256 for metadata embedding
    combined_hashes = []
    for p in source_csv_paths:
        combined_hashes.append(f"{os.path.basename(p)}:{get_file_sha256(p)}")
    meta_str = ";".join(combined_hashes)

    png_path = os.path.join(FIG_DIR, f"{base_name}.png")
    pdf_path = os.path.join(FIG_DIR, f"{base_name}.pdf")

    # Before stats
    before_png_sz = os.path.getsize(png_path) if os.path.exists(png_path) else None
    before_pdf_sz = os.path.getsize(pdf_path) if os.path.exists(pdf_path) else None
    before_png_h = get_file_sha256(png_path)
    before_pdf_h = get_file_sha256(pdf_path)

    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", metadata={"Keywords": meta_str})
    plt.close(fig)

    after_png_sz = os.path.getsize(png_path)
    after_pdf_sz = os.path.getsize(pdf_path)
    after_png_h = get_file_sha256(png_path)
    after_pdf_h = get_file_sha256(pdf_path)

    print(f"\n[FIGURE SAVED: {base_name}]")
    print(f"  PNG: {after_png_sz} bytes | SHA-256: {after_png_h}")
    print(f"  PDF: {after_pdf_sz} bytes | SHA-256: {after_pdf_h}")
    print(f"  Embedded Metadata CSV Hashes: {meta_str}")

def make_f_a5():
    csv_p = os.path.join(DATA_DIR, "security_ablation_runs.csv")
    df = pd.read_csv(csv_p)
    p2 = df[df["series"] == "P2"].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)

    # Panel 1: k=6
    k6_cfgs = ["A0", "A2", "A3", "A4", "A5"]
    k6_labels = {"A0": "A0 (Full)", "A2": "A2 (NoRepAssign)", "A3": "A3 (NoRepLeader)", "A4": "A4 (NoML)", "A5": "A5 (NoMitig)"}
    colors_k6 = [C_PRIMARY, C_TEAL, C_SECONDARY, C_RED, C_ACCENT]

    f_vals = np.array([0.0, 0.10, 0.30, 0.40, 0.50])
    theory_k6 = (1.0 - (1.0 - f_vals)**6) * 100.0

    print("--- F_A5 Plotted Series Check ---")
    print("Theoretical k=6 curve:", theory_k6)

    for idx, cfg in enumerate(k6_cfgs):
        sub = p2[p2["config"] == cfg]
        grp = sub.groupby("attack_pct")["attack_success_pct"].agg(["mean", "std", "count"])
        ci = 1.96 * (grp["std"] / np.sqrt(grp["count"].replace(0, 1)))
        print(f"k=6 {cfg} means:", grp["mean"].values)
        ax1.plot(grp.index, grp["mean"], marker="o", label=k6_labels[cfg], color=colors_k6[idx], linewidth=1.8)
        ax1.fill_between(grp.index, np.maximum(0, grp["mean"] - ci), np.minimum(100, grp["mean"] + ci), color=colors_k6[idx], alpha=0.12)

    ax1.plot(f_vals * 100.0, theory_k6, linestyle="--", color="black", linewidth=1.5, label="Expected $1-(1-f)^6$")
    ax1.set_xlabel("Malicious Node Fraction (%)")
    ax1.set_ylabel("Attack Success Proxy (%)")
    ax1.set_title("Multi-Shard Family ($k=6$)")
    ax1.set_ylim(-2, 105)
    ax1.legend(loc="upper left", framealpha=0.9)

    # Panel 2: k=1
    k1_cfgs = ["A1", "A8"]
    k1_labels = {"A1": "A1 (Single Shard)", "A8": "A8 (Bare Baseline)"}
    colors_k1 = [C_PRIMARY, C_RED]
    theory_k1 = f_vals * 100.0

    print("Theoretical k=1 curve:", theory_k1)
    for idx, cfg in enumerate(k1_cfgs):
        sub = p2[p2["config"] == cfg]
        grp = sub.groupby("attack_pct")["attack_success_pct"].agg(["mean", "std", "count"])
        ci = 1.96 * (grp["std"] / np.sqrt(grp["count"].replace(0, 1)))
        print(f"k=1 {cfg} means:", grp["mean"].values)
        ax2.plot(grp.index, grp["mean"], marker="s", label=k1_labels[cfg], color=colors_k1[idx], linewidth=1.8)
        ax2.fill_between(grp.index, np.maximum(0, grp["mean"] - ci), np.minimum(100, grp["mean"] + ci), color=colors_k1[idx], alpha=0.12)

    ax2.plot(f_vals * 100.0, theory_k1, linestyle="--", color="black", linewidth=1.5, label="Expected $1-(1-f)^1$")
    ax2.set_xlabel("Malicious Node Fraction (%)")
    ax2.set_title("Single-Shard Family ($k=1$)")
    ax2.legend(loc="upper left", framealpha=0.9)

    save_fig_with_metadata(fig, "F_A5_attack_sweep", [csv_p])

def make_f_a9():
    csv_p = os.path.join(DATA_DIR, "mitigation_metrics_summary.csv")
    df = pd.read_csv(csv_p).set_index("config")

    cfg_order = ["A0", "A1", "A2", "A3", "A4", "A5", "A6", "A8"]
    cfg_labels = ["A0\n(Full)", "A1\n(NoShard)", "A2\n(NoRepAssign)", "A3\n(NoRepLdr)", "A4\n(NoML)", "A5\n(NoMitig)", "A6\n(NoEWMA)", "A8\n(Bare)"]

    sub = df.loc[cfg_order]
    means = sub["mal_participation_mean"].values
    ci_lo = sub["mal_participation_ci_lo"].values
    ci_hi = sub["mal_participation_ci_hi"].values

    err_lo = np.maximum(0, means - ci_lo)
    err_hi = np.maximum(0, ci_hi - means)
    yerr = [err_lo, err_hi]

    print("--- F_A9 Plotted Series Check ---")
    print("Participation means:", means)
    print("Participation CI lo:", ci_lo)
    print("Participation CI hi:", ci_hi)

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    x = np.arange(len(cfg_order))

    for idx, cfg in enumerate(cfg_order):
        m = means[idx]
        e = [yerr[0][idx], yerr[1][idx]]
        if cfg in ["A4", "A5", "A8"]:
            bar = ax.bar(x[idx], m, yerr=[[e[0]], [e[1]]], capsize=4, color="#fee0d2", edgecolor=C_RED, hatch="//", width=0.55, linewidth=1.2)
            ax.text(x[idx], 102, "100% by construction", ha="center", va="bottom", fontsize=7.5, rotation=90, color=C_RED, fontweight="bold")
        else:
            c = C_PRIMARY if m > 1.0 else C_TEAL
            bar = ax.bar(x[idx], m, yerr=[[e[0]], [e[1]]], capsize=4, color=c, edgecolor="black", alpha=0.85, width=0.55)
            ax.annotate(f"{m:.1f}%", xy=(x[idx], m), xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(cfg_labels)
    ax.set_ylabel("Malicious Participation Share (%)")
    ax.set_xlabel("Architecture Configuration")
    ax.set_ylim(-2, 130)

    save_fig_with_metadata(fig, "F_A9_malicious_participation", [csv_p])

def make_f_a6():
    prim_p = os.path.join(DATA_DIR, "detection_ablation.csv")
    hard_p = os.path.join(DATA_DIR, "detection_hard_cv.csv")

    p_df = pd.read_csv(prim_p)
    h_df = pd.read_csv(hard_p)

    models = ["IF_only", "RF_only", "RF_IF_average", "Stacked_Full"]
    labels = ["IF alone", "RF alone", "RF+IF Average", "Stacked Ensemble"]

    p_agg = p_df.groupby("model").agg({"f1": ["mean", "std"], "auc": ["mean", "std"]}).loc[models]
    h_agg = h_df.groupby("model").agg({"f1": ["mean", "std"], "auc": ["mean", "std"]}).loc[models]

    print("--- F_A6 Plotted Series Check ---")
    print("Primary F1 means:", p_agg[("f1", "mean")].values)
    print("Hard F1 means:", h_agg[("f1", "mean")].values)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    x = np.arange(len(models))
    w = 0.35

    # Primary panel
    f1_p = p_agg[("f1", "mean")].values
    f1_p_sd = p_agg[("f1", "std")].values
    auc_p = p_agg[("auc", "mean")].values * 100.0
    auc_p_sd = p_agg[("auc", "std")].values * 100.0

    ax1.bar(x - w/2, f1_p, w, yerr=f1_p_sd, capsize=4, label="F1-Score (%)", color=C_PRIMARY, alpha=0.85, edgecolor="black")
    ax1.bar(x + w/2, auc_p, w, yerr=auc_p_sd, capsize=4, label="ROC-AUC (×100)", color=C_TEAL, alpha=0.85, edgecolor="black")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=15)
    ax1.set_ylabel("Metric Value (%)")
    ax1.set_title("Primary Dataset (8,000 Samples)")
    ax1.set_ylim(50, 103)
    ax1.legend(loc="lower left")

    # Hard panel
    f1_h = h_agg[("f1", "mean")].values
    f1_h_sd = h_agg[("f1", "std")].values
    auc_h = h_agg[("auc", "mean")].values * 100.0
    auc_h_sd = h_agg[("auc", "std")].values * 100.0

    ax2.bar(x - w/2, f1_h, w, yerr=f1_h_sd, capsize=4, label="F1-Score (%)", color=C_PRIMARY, alpha=0.85, edgecolor="black")
    ax2.bar(x + w/2, auc_h, w, yerr=auc_h_sd, capsize=4, label="ROC-AUC (×100)", color=C_TEAL, alpha=0.85, edgecolor="black")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=15)
    ax2.set_title("Hard Dataset (4,500 Samples)")

    save_fig_with_metadata(fig, "F_A6_detection_ablation", [prim_p, hard_p])

def make_f_a10():
    csv_p = os.path.join(DATA_DIR, "canonical_table_5_9.csv")
    df = pd.read_csv(csv_p)

    nodes = df["nodes"].values
    shards = df["shards"].values
    prop_tps = df["proposed_tps"].values
    pow_tps = df["pow_tps"].values

    tps_per_shard = prop_tps / shards
    tps_ratio = prop_tps / pow_tps

    print("--- F_A10 Plotted Series Check ---")
    print("Nodes:", nodes)
    print("TPS per shard:", tps_per_shard)
    print("Proposed / PoW TPS ratio:", tps_ratio)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    # Left: TPS per shard
    ax1.plot(nodes, tps_per_shard, marker="o", color=C_PRIMARY, linewidth=1.8, label="Proposed TPS / Shard")
    for n, s, t in zip(nodes[::2], shards[::2], tps_per_shard[::2]):
        ax1.annotate(f"k={s}", xy=(n, t), xytext=(0, 6), textcoords="offset points", fontsize=8, ha="center")
    ax1.set_xlabel("Network Size (Nodes, $N$)")
    ax1.set_ylabel("Proposed Throughput per Shard (TPS / Shard)")
    ax1.set_title("Scaling of Shard-Normalized Throughput")

    # Right: Ratio vs PoW
    ax2.plot(nodes, tps_ratio, marker="s", color=C_SECONDARY, linewidth=1.8, label="Proposed / PoW TPS Ratio")
    ax2.axhline(1.0, color=C_GRAY, linestyle="--", linewidth=1.2, label="Parity Baseline (1.0)")
    ax2.set_xlabel("Network Size (Nodes, $N$)")
    ax2.set_ylabel("Throughput Ratio (Proposed / PoW)")
    ax2.set_title("Benchmark Throughput Ratio (Non-Causal)")
    ax2.legend(loc="lower right")

    save_fig_with_metadata(fig, "F_A10_canonical_decomposition", [csv_p])

def make_f_a11():
    csv_p = os.path.join(DATA_DIR, "security_ablation_runs.csv")
    sum_p = os.path.join(DATA_DIR, "security_ablation_summary.csv")

    runs = pd.read_csv(csv_p)
    p1_runs = runs[runs["series"] == "P1"].copy()
    sum_df = pd.read_csv(sum_p).set_index("config")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True, gridspec_kw={"width_ratios": [5, 2]})

    # k=6 configs
    k6_cfgs = ["A0", "A2", "A3", "A4", "A5", "A6"]
    k6_labels = ["A0\n(Full)", "A2\n(NoRepAssign)", "A3\n(NoRepLdr)", "A4\n(NoML)", "A5\n(NoMitig)", "A6\n(NoEWMA)"]
    x1 = np.arange(len(k6_cfgs))

    k6_means = [sum_df.loc[c, "mean_attack_pct"] for c in k6_cfgs]
    k6_ci_lo = [sum_df.loc[c, "ci95_lo"] for c in k6_cfgs]
    k6_ci_hi = [sum_df.loc[c, "ci95_hi"] for c in k6_cfgs]
    err1 = [np.array(k6_means) - np.array(k6_ci_lo), np.array(k6_ci_hi) - np.array(k6_means)]

    ax1.bar(x1, k6_means, yerr=err1, capsize=4, color=C_PRIMARY, alpha=0.85, edgecolor="black", width=0.55, label="Mean ± 95% CI")
    for idx, cfg in enumerate(k6_cfgs):
        seed_vals = p1_runs[p1_runs["config"] == cfg]["attack_success_pct"].values
        ax1.scatter([x1[idx]] * len(seed_vals), seed_vals, color=C_RED, zorder=4, s=25, alpha=0.8)

    ax1.set_xticks(x1)
    ax1.set_xticklabels(k6_labels)
    ax1.set_ylabel("Attack Success Proxy (%)")
    ax1.set_title("Multi-Shard Configurations ($k=6$, $m=5$ vs A0)")
    ax1.set_ylim(-3, 105)

    # k=1 configs
    k1_cfgs = ["A1", "A8"]
    k1_labels = ["A1\n(Single Shard)", "A8\n(Bare Baseline)"]
    x2 = np.arange(len(k1_cfgs))

    k1_means = [sum_df.loc[c, "mean_attack_pct"] for c in k1_cfgs]
    k1_ci_lo = [sum_df.loc[c, "ci95_lo"] for c in k1_cfgs]
    k1_ci_hi = [sum_df.loc[c, "ci95_hi"] for c in k1_cfgs]
    err2 = [np.array(k1_means) - np.array(k1_ci_lo), np.array(k1_ci_hi) - np.array(k1_means)]

    ax2.bar(x2, k1_means, yerr=err2, capsize=4, color=C_SECONDARY, alpha=0.85, edgecolor="black", width=0.45)
    for idx, cfg in enumerate(k1_cfgs):
        seed_vals = p1_runs[p1_runs["config"] == cfg]["attack_success_pct"].values
        ax2.scatter([x2[idx]] * len(seed_vals), seed_vals, color=C_RED, zorder=4, s=25, alpha=0.8, label="Seeds" if idx == 0 else "")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(k1_labels)
    ax2.set_title("Single-Shard Family ($k=1$)")
    ax2.legend(loc="upper right")

    save_fig_with_metadata(fig, "F_A11_security_p1_attack_success", [csv_p, sum_p])

if __name__ == "__main__":
    print("================================================================================")
    print("GENERATING REVISED ACTIVE PUBLICATION FIGURES WITH SHA-256 METADATA EMBEDDING")
    print("================================================================================")
    make_f_a5()
    make_f_a9()
    make_f_a6()
    make_f_a10()
    make_f_a11()
