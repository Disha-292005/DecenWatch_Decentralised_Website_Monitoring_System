#!/usr/bin/env python3
"""
src/make_figures.py
Generates all publication-quality figures for the revision package:
  - F_A1_throughput_pct_of_full (PNG + PDF)
  - F_A2_latency_pct_of_full (PNG + PDF)
  - F_A3_tornado_contribution (PNG + PDF)
  - F_A4_ladder (PNG + PDF)
  - F_A5_attack_sweep (PNG + PDF)
  - F_A6_detection_ablation (PNG + PDF)
  - F_A7_latency_stages (PNG + PDF)
  - F_A8_scale_sweep (PNG + PDF)
Note: F_R1 is skipped in accordance with Decision Rule D3 (provenance audit).

Style guidelines:
  - 300 dpi PNG + vector PDF
  - Color-blind-safe palette
  - Explicit axis labels with units
  - Error bars representing 95% confidence intervals
  - No chart titles inside the canvas (captions go in captions.md)
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Styling setup
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 13,
    "figure.autolayout": True,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--"
})

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# Colors
C_PRIMARY = "#2b5c8f"    # Slate blue
C_SECONDARY = "#d95f02"  # Coral/orange
C_ACCENT = "#7570b3"     # Purple
C_TEAL = "#1b9e77"       # Teal green
C_GRAY = "#666666"       # Dark gray
C_RED = "#e41a1c"        # Red

def save_fig(fig, base_name):
    png_path = os.path.join(FIG_DIR, f"{base_name}.png")
    pdf_path = os.path.join(FIG_DIR, f"{base_name}.pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {base_name}.png and {base_name}.pdf")

def make_all_figures():
    runs_df = pd.read_csv(os.path.join(DATA_DIR, "ablation_runs.csv"))
    summary_df = pd.read_csv(os.path.join(DATA_DIR, "ablation_summary.csv"))
    det_df = pd.read_csv(os.path.join(DATA_DIR, "detection_ablation.csv"))

    # Filter P1 leave-one-out configs
    p1_summary = summary_df[(summary_df["series"] == "P1") & (summary_df["status"] == "OK")].copy()
    loo_summary = p1_summary[p1_summary["config"].isin(["A0", "A1", "A2", "A3", "A4", "A5", "A6", "A8"])].copy()

    # -------------------------------------------------------------------------
    # F_A1: Throughput as % of Full per config
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 4.8))
    configs = loo_summary["config"].values
    tps_pct = loo_summary["tps_pct_of_full"].values
    err_lo = tps_pct - loo_summary["tps_pct_ci_lo"].values
    err_hi = loo_summary["tps_pct_ci_hi"].values - tps_pct
    yerr = [err_lo, err_hi]

    bars = ax.bar(configs, tps_pct, yerr=yerr, capsize=4, color=C_PRIMARY, edgecolor="black", alpha=0.85, width=0.55)
    ax.axhline(100.0, color=C_RED, linestyle="--", linewidth=1.5, label="Full System (100%)")
    ax.set_xlabel("Ablation Configuration")
    ax.set_ylabel("Throughput (% of Full System)")
    ax.legend(loc="upper left")
    save_fig(fig, "F_A1_throughput_pct_of_full")

    # -------------------------------------------------------------------------
    # F_A2: Consensus Latency as % of Full per config
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 4.8))
    lat_pct = loo_summary["lat_pct_of_full"].values
    l_err_lo = lat_pct - loo_summary["lat_pct_ci_lo"].values
    l_err_hi = loo_summary["lat_pct_ci_hi"].values - lat_pct
    yerr_lat = [l_err_lo, l_err_hi]

    ax.bar(configs, lat_pct, yerr=yerr_lat, capsize=4, color=C_SECONDARY, edgecolor="black", alpha=0.85, width=0.55)
    ax.axhline(100.0, color=C_PRIMARY, linestyle="--", linewidth=1.5, label="Full System (100%)")
    ax.set_xlabel("Ablation Configuration")
    ax.set_ylabel("Consensus Latency (% of Full System)")
    ax.legend(loc="upper left")
    save_fig(fig, "F_A2_latency_pct_of_full")

    # -------------------------------------------------------------------------
    # F_A3: Tornado plot of contributions (Throughput loss % and Latency increase %)
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    comp_configs = ["A1", "A2", "A3", "A4", "A5", "A6"]
    comp_names = [
        "NoSharding (A1)", "NoRepAssign (A2)", "NoRepLeader (A3)",
        "NoML (A4)", "NoMitigation (A5)", "NoEWMA (A6)"
    ]
    sub_tornado = p1_summary[p1_summary["config"].isin(comp_configs)].set_index("config").loc[comp_configs]

    tps_loss = sub_tornado["tps_loss_pct"].values
    tps_loss_err = [
        tps_loss - sub_tornado["tps_loss_ci_lo"].values,
        sub_tornado["tps_loss_ci_hi"].values - tps_loss
    ]

    lat_inc = sub_tornado["lat_increase_pct"].values
    lat_inc_err = [
        lat_inc - sub_tornado["lat_increase_ci_lo"].values,
        sub_tornado["lat_increase_ci_hi"].values - lat_inc
    ]

    y_pos = np.arange(len(comp_names))

    ax1.barh(y_pos, tps_loss, xerr=tps_loss_err, capsize=3, color=C_PRIMARY, alpha=0.85, edgecolor="black")
    ax1.axvline(0, color="black", linewidth=0.8)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(comp_names)
    ax1.set_xlabel("Throughput Loss (%) relative to Full")
    ax1.invert_yaxis()

    ax2.barh(y_pos, lat_inc, xerr=lat_inc_err, capsize=3, color=C_SECONDARY, alpha=0.85, edgecolor="black")
    ax2.axvline(0, color="black", linewidth=0.8)
    ax2.set_xlabel("Latency Increase (%) relative to Full")

    save_fig(fig, "F_A3_tornado_contribution")

    # -------------------------------------------------------------------------
    # F_A4: Cumulative ladder (L0 -> L1 -> L2 -> L3)
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))
    ladder_cfgs = ["L0", "L1", "L2", "L3"]
    ladder_labels = ["L0: Bare", "L1: +Sharding", "L2: +ML & Rep", "L3: +Mitigation (Full)"]
    sub_ladder = p1_summary[p1_summary["config"].isin(ladder_cfgs)].set_index("config").loc[ladder_cfgs]

    l_tps = sub_ladder["tps_pct_of_full"].values
    l_lat = sub_ladder["lat_pct_of_full"].values

    ax1.plot(ladder_labels, l_tps, marker="o", color=C_PRIMARY, linewidth=2, markersize=8)
    ax1.axhline(100.0, color=C_RED, linestyle="--", alpha=0.7, label="Full (100%)")
    ax1.set_ylabel("Throughput (% of Full)")
    ax1.set_xlabel("Cumulative Ladder Rung")
    ax1.tick_params(axis='x', rotation=15)
    ax1.legend(loc="upper right")

    ax2.plot(ladder_labels, l_lat, marker="s", color=C_SECONDARY, linewidth=2, markersize=8)
    ax2.axhline(100.0, color=C_PRIMARY, linestyle="--", alpha=0.7, label="Full (100%)")
    ax2.set_ylabel("Consensus Latency (% of Full)")
    ax2.set_xlabel("Cumulative Ladder Rung")
    ax2.tick_params(axis='x', rotation=15)
    ax2.legend(loc="upper right")

    save_fig(fig, "F_A4_ladder")

    # -------------------------------------------------------------------------
    # F_A5: Series P2 Attack Sweep
    # -------------------------------------------------------------------------
    p2_df = runs_df[runs_df["series"] == "P2"].copy()
    fig, ax = plt.subplots(figsize=(8, 4.8))
    display_cfgs = ["A0", "A1", "A2", "A4", "A5"]
    cfg_labels = {"A0": "Full (A0)", "A1": "NoSharding (A1)", "A2": "NoRepAssign (A2)", "A4": "NoML (A4)", "A5": "NoMitigation (A5)"}
    palette = [C_PRIMARY, C_SECONDARY, C_TEAL, C_RED, C_ACCENT]

    for idx, cfg in enumerate(display_cfgs):
        sub = p2_df[p2_df["config"] == cfg]
        grp = sub.groupby("attack_pct")["throughput_value"].agg(["mean", "std", "count"])
        grp["ci"] = 1.96 * (grp["std"] / np.sqrt(grp["count"]))
        norm_mean = (grp["mean"] / p1_summary[p1_summary["config"] == "A0"]["tps_mean"].values[0]) * 100.0
        norm_ci = (grp["ci"] / p1_summary[p1_summary["config"] == "A0"]["tps_mean"].values[0]) * 100.0
        ax.plot(grp.index, norm_mean, marker="o", label=cfg_labels[cfg], color=palette[idx], linewidth=1.8)
        ax.fill_between(grp.index, norm_mean - norm_ci, norm_mean + norm_ci, color=palette[idx], alpha=0.15)

    ax.set_xlabel("Malicious Node Fraction (%)")
    ax.set_ylabel("Normalised Throughput (% of Full)")
    ax.legend(loc="center right")
    save_fig(fig, "F_A5_attack_sweep")

    # -------------------------------------------------------------------------
    # F_A6: Series D Detection Ablation (F1 and AUC)
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 4.8))
    det_summary = det_df.groupby("model").agg({"f1": ["mean", "std"], "auc": ["mean", "std"]}).loc[
        ["IF_only", "RF_only", "RF_IF_average", "Stacked_Full"]
    ]
    model_labels = ["IF alone", "RF alone", "RF+IF Average", "Stacked Ensemble (Full)"]
    x = np.arange(len(model_labels))
    w = 0.35

    f1_mean = det_summary[("f1", "mean")].values
    f1_std = det_summary[("f1", "std")].values
    auc_mean = det_summary[("auc", "mean")].values * 100.0
    auc_std = det_summary[("auc", "std")].values * 100.0

    ax.bar(x - w/2, f1_mean, w, yerr=f1_std, capsize=4, label="F1-Score (%)", color=C_PRIMARY, alpha=0.85, edgecolor="black")
    ax.bar(x + w/2, auc_mean, w, yerr=auc_std, capsize=4, label="ROC-AUC (×100)", color=C_TEAL, alpha=0.85, edgecolor="black")
    ax.set_xticks(x)
    ax.set_xticklabels(model_labels)
    ax.set_ylabel("Metric Value (%)")
    ax.set_ylim(90, 102)
    ax.legend(loc="lower right")
    save_fig(fig, "F_A6_detection_ablation")

    # -------------------------------------------------------------------------
    # F_A7: Latency Stage Breakdown (P1 Full)
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4.5))
    a0_runs = runs_df[(runs_df["series"] == "P1") & (runs_df["config"] == "A0")]
    stage_means = [
        a0_runs["stage_probe_ms"].mean(),
        a0_runs["stage_feat_ms"].mean(),
        a0_runs["stage_ml_ms"].mean(),
        a0_runs["stage_consensus_ms"].mean(),
        a0_runs["stage_commit_ms"].mean()
    ]
    stage_names = ["Probing", "Feature Extract", "ML Scoring", "Shard Consensus", "Commit"]
    stage_colors = [C_GRAY, C_ACCENT, C_TEAL, C_PRIMARY, C_SECONDARY]

    bottom = 0.0
    for idx, (sm, sn, sc) in enumerate(zip(stage_means, stage_names, stage_colors)):
        ax.bar(["Full System (A0)"], [sm], bottom=bottom, label=sn, color=sc, edgecolor="black", width=0.45)
        bottom += sm

    ax.set_ylabel("Latency Breakdown (ms)")
    ax.legend(loc="upper right")
    save_fig(fig, "F_A7_latency_stages")

    # -------------------------------------------------------------------------
    # F_A9: Series P1 Malicious Participation Share across Configurations
    # -------------------------------------------------------------------------
    mit_df = pd.read_csv(os.path.join(DATA_DIR, "mitigation_metrics_summary.csv"))
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    cfg_order = ["A0", "A1", "A2", "A3", "A4", "A5", "A6", "A8"]
    cfg_labels = {
        "A0": "A0\n(Full)",
        "A1": "A1\n(NoSharding)",
        "A2": "A2\n(NoRepAssign)",
        "A3": "A3\n(NoRepLeader)",
        "A4": "A4\n(NoML)",
        "A5": "A5\n(NoMitigation)",
        "A6": "A6\n(NoEWMA)",
        "A8": "A8\n(BareBaseline)"
    }
    sub_mit = mit_df.set_index("config").loc[cfg_order]
    m_shares = sub_mit["mal_participation_mean"].values
    err_lo = m_shares - sub_mit["mal_participation_ci_lo"].values
    err_hi = sub_mit["mal_participation_ci_hi"].values - m_shares
    yerr_part = [np.maximum(0, err_lo), np.maximum(0, err_hi)]

    bar_colors = [C_PRIMARY if m < 50 else C_RED for m in m_shares]
    bars = ax.bar(
        [cfg_labels[c] for c in cfg_order],
        m_shares,
        yerr=yerr_part,
        capsize=4,
        color=bar_colors,
        edgecolor="black",
        alpha=0.85,
        width=0.55
    )
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f"{height:.1f}%",
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_ylabel("Malicious Participation Share (%)")
    ax.set_xlabel("Architecture Configuration")
    ax.set_ylim(0, 115)
    save_fig(fig, "F_A9_malicious_participation")

def make_active_figures():
    """Generates only active figures for the revised thesis deliverable."""
    sec_runs = pd.read_csv(os.path.join(DATA_DIR, "security_ablation_runs.csv"))
    det_df = pd.read_csv(os.path.join(DATA_DIR, "detection_ablation.csv"))
    mit_df = pd.read_csv(os.path.join(DATA_DIR, "mitigation_metrics_summary.csv"))

    # 1. F_A5: Attack Sweep (Attack success rate vs malicious node fraction)
    p2_df = sec_runs[sec_runs["series"] == "P2"].copy()
    fig, ax = plt.subplots(figsize=(8, 4.8))
    display_cfgs = ["A0", "A2", "A3", "A4", "A5"]
    cfg_labels = {
        "A0": "Full System (A0)",
        "A2": "NoRepAssign (A2)",
        "A3": "NoRepLeader (A3)",
        "A4": "NoML (A4)",
        "A5": "NoMitigation (A5)"
    }
    palette = [C_PRIMARY, C_TEAL, C_SECONDARY, C_RED, C_ACCENT]

    for idx, cfg in enumerate(display_cfgs):
        sub = p2_df[p2_df["config"] == cfg]
        grp = sub.groupby("attack_pct")["attack_success_pct"].agg(["mean", "std", "count"])
        ci = 1.96 * (grp["std"] / np.sqrt(grp["count"].replace(0, 1)))
        ax.plot(grp.index, grp["mean"], marker="o", label=cfg_labels[cfg], color=palette[idx], linewidth=1.8)
        ax.fill_between(grp.index, np.maximum(0, grp["mean"] - ci), np.minimum(100, grp["mean"] + ci), color=palette[idx], alpha=0.15)

    ax.set_xlabel("Malicious Node Fraction (%)")
    ax.set_ylabel("Attack Success Rate (%)")
    ax.set_ylim(-2, 105)
    ax.legend(loc="upper left")
    save_fig(fig, "F_A5_attack_sweep")

    # 2. F_A6: Detection Ablation
    fig, ax = plt.subplots(figsize=(8, 4.8))
    det_summary = det_df.groupby("model").agg({"f1": ["mean", "std"], "auc": ["mean", "std"]}).loc[
        ["IF_only", "RF_only", "RF_IF_average", "Stacked_Full"]
    ]
    model_labels = ["IF alone", "RF alone", "RF+IF Average", "Stacked Ensemble (Full)"]
    x = np.arange(len(model_labels))
    w = 0.35

    f1_mean = det_summary[("f1", "mean")].values
    f1_std = det_summary[("f1", "std")].values
    auc_mean = det_summary[("auc", "mean")].values * 100.0
    auc_std = det_summary[("auc", "std")].values * 100.0

    ax.bar(x - w/2, f1_mean, w, yerr=f1_std, capsize=4, label="F1-Score (%)", color=C_PRIMARY, alpha=0.85, edgecolor="black")
    ax.bar(x + w/2, auc_mean, w, yerr=auc_std, capsize=4, label="ROC-AUC (×100)", color=C_TEAL, alpha=0.85, edgecolor="black")
    ax.set_xticks(x)
    ax.set_xticklabels(model_labels)
    ax.set_ylabel("Metric Value (%)")
    ax.set_ylim(90, 102)
    ax.legend(loc="lower right")
    save_fig(fig, "F_A6_detection_ablation")

    # 3. F_A9: Malicious Participation Share
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    cfg_order = ["A0", "A1", "A2", "A3", "A4", "A5", "A6", "A8"]
    cfg_plot_labels = {
        "A0": "A0\n(Full)",
        "A1": "A1\n(NoShard)",
        "A2": "A2\n(NoRepAssign)",
        "A3": "A3\n(NoRepLdr)",
        "A4": "A4\n(NoML)",
        "A5": "A5\n(NoMitig)",
        "A6": "A6\n(NoEWMA)",
        "A8": "A8\n(Bare)"
    }
    sub_mit = mit_df.set_index("config").loc[cfg_order]
    m_shares = sub_mit["mal_participation_mean"].values
    err_lo = m_shares - sub_mit["mal_participation_ci_lo"].values
    err_hi = sub_mit["mal_participation_ci_hi"].values - m_shares
    yerr_part = [np.maximum(0, err_lo), np.maximum(0, err_hi)]

    bar_colors = [C_PRIMARY if m < 50 else C_RED for m in m_shares]
    bars = ax.bar(
        [cfg_plot_labels[c] for c in cfg_order],
        m_shares,
        yerr=yerr_part,
        capsize=4,
        color=bar_colors,
        edgecolor="black",
        alpha=0.85,
        width=0.55
    )
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f"{height:.1f}%",
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_ylabel("Malicious Participation Share (%)")
    ax.set_xlabel("Architecture Configuration")
    ax.set_ylim(0, 115)
    save_fig(fig, "F_A9_malicious_participation")

if __name__ == "__main__":
    make_active_figures()

