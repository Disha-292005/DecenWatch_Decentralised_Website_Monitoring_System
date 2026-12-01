"""Generate an evidence-backed comparison chart of latency, throughput, non-RL batching,
and RL vs. static controller performance from serialized benchmark JSON files.
"""

import json
import os
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LATENCY_JSON = os.path.join(ROOT, "perf", "final", "latency_throughput.json")
W2_JSON = os.path.join(ROOT, "perf", "results", "w2_results.json")
EVAL_JSON = os.path.join(ROOT, "rl_v4", "artifacts", "evaluation_results.json")
OUT_PATH = os.path.join(
    ROOT, "final_documentation", "graphs", "fig_throughput_latency_and_rl_comparison.png"
)


def main():
    with open(LATENCY_JSON, "r", encoding="utf-8") as f:
        lat_data = json.load(f)["benchmarks"]
    with open(W2_JSON, "r", encoding="utf-8") as f:
        w2_data = json.load(f)
    with open(EVAL_JSON, "r", encoding="utf-8") as f:
        rl_data = json.load(f)["main_threat_model"]

    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=200)
    fig.suptitle(
        "DecenWatch Performance: Static ML Pipeline, Non-RL Batching Gains, and RL NO-GO Comparison",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    fleet_keys = ["N_10", "N_20", "N_50"]
    fleet_labels = ["N=10", "N=20", "N=50"]
    x = np.arange(len(fleet_keys))
    width = 0.26

    # Panel A: Consensus Engine p50 Latency
    ax = axes[0, 0]
    shipped_p50 = [lat_data[k]["shipped_baseline"]["p50_latency_ms"] for k in fleet_keys]
    shadow_p50 = [lat_data[k]["shadow_mode"]["p50_latency_ms"] for k in fleet_keys]
    cutover_p50 = [lat_data[k]["cutover_candidate"]["p50_latency_ms"] for k in fleet_keys]

    b1 = ax.bar(x - width, shipped_p50, width, label="Shipped Static", color="#4C78A8")
    b2 = ax.bar(x, shadow_p50, width, label="Shadow Mode (v3)", color="#F58518")
    b3 = ax.bar(x + width, cutover_p50, width, label="Cutover Candidate v3", color="#54A24B")
    ax.set_xticks(x)
    ax.set_xticklabels(fleet_labels)
    ax.set_ylabel("p50 Latency (ms)")
    ax.set_title("A. Consensus Engine Latency (Micro-Benchmark)")
    ax.legend(frameon=True, fontsize=8.5)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)

    # Panel B: Consensus Engine Throughput (reports/sec)
    ax = axes[0, 1]
    shipped_tp = [lat_data[k]["shipped_baseline"]["throughput_reports_per_sec"] for k in fleet_keys]
    shadow_tp = [lat_data[k]["shadow_mode"]["throughput_reports_per_sec"] for k in fleet_keys]
    cutover_tp = [lat_data[k]["cutover_candidate"]["throughput_reports_per_sec"] for k in fleet_keys]

    b1 = ax.bar(x - width, shipped_tp, width, label="Shipped Static", color="#4C78A8")
    b2 = ax.bar(x, shadow_tp, width, label="Shadow Mode (v3)", color="#F58518")
    b3 = ax.bar(x + width, cutover_tp, width, label="Cutover Candidate v3", color="#54A24B")
    ax.set_xticks(x)
    ax.set_xticklabels(fleet_labels)
    ax.set_ylabel("Throughput (reports/sec)")
    ax.set_title("B. Consensus Engine Throughput (Micro-Benchmark)")
    ax.legend(frameon=True, fontsize=8.5)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 8.0, f"{h:.0f}", ha="center", va="bottom", fontsize=7.5)

    # Panel C: Non-RL HTTP Batching Gains (/report vs /reports/batch)
    ax = axes[1, 0]
    batch_labels = ["/report\n(B=1)", "B=1", "B=5", "B=10", "B=20", "B=50"]
    tp_vals = [w2_data["/report"]["throughput_rep_s"]] + [
        w2_data["/reports/batch"][b]["throughput_rep_s"] for b in ["1", "5", "10", "20", "50"]
    ]
    lat_vals = [w2_data["/report"]["p50_ms"]] + [
        w2_data["/reports/batch"][b]["p50_ms"] for b in ["1", "5", "10", "20", "50"]
    ]
    bx = np.arange(len(batch_labels))
    bars = ax.bar(bx, tp_vals, width=0.55, color="#4C78A8", alpha=0.85, label="Throughput (rep/s)")
    ax.set_xticks(bx)
    ax.set_xticklabels(batch_labels)
    ax.set_ylabel("Throughput (reports/sec)", color="#4C78A8")
    ax.set_ylim(0, max(tp_vals) * 1.25)
    ax.set_title("C. Non-RL HTTP Batching: Throughput & p50 Latency")
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)

    ax2 = ax.twinx()
    ax2.grid(False)
    ax2.plot(bx, lat_vals, color="#E45756", marker="o", linewidth=2, label="p50 Latency (ms)")
    ax2.set_ylabel("p50 Request Latency (ms)", color="#E45756")
    ax2.set_ylim(0, max(lat_vals) * 1.3)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True, fontsize=8.5)

    # Panel D: Closed-Loop RL vs Static Baseline (HELDOUT)
    ax = axes[1, 1]
    ctrl_keys = ["static_defaults", "best_static", "contextual_bandit", "ppo_discrete", "ppo_continuous"]
    ctrl_names = ["Static\nDefaults", "Best\nStatic", "LinUCB\nBandit", "PPO\nDiscrete", "PPO\nContinuous"]
    rewards = [rl_data[k]["mean_reward"] for k in ctrl_keys]
    colors = ["#72B7B2", "#54A24B", "#E45756", "#E45756", "#E45756"]
    cx = np.arange(len(ctrl_keys))
    bars = ax.bar(cx, rewards, width=0.55, color=colors)
    ax.axhline(rl_data["best_static"]["mean_reward"], color="#54A24B", linestyle="--", linewidth=1.2, alpha=0.8)
    ax.set_xticks(cx)
    ax.set_xticklabels(ctrl_names)
    ax.set_ylabel("HELDOUT Mean Reward (200 Scenarios)")
    ax.set_ylim(30, 38.5)
    ax.set_title("D. Closed-Loop RL vs Static Baselines (NO-GO Verdict)")
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.15, f"{h:.2f}", ha="center", va="bottom", fontsize=8)

    fig.text(
        0.5,
        0.01,
        "Sources: perf/final/latency_throughput.json | perf/results/w2_results.json | rl_v4/artifacts/evaluation_results.json (No RL advantage over static).",
        ha="center",
        fontsize=8.5,
        color="#444444",
    )
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    plt.savefig(OUT_PATH, dpi=200)
    print(f"Saved: {OUT_PATH}")


if __name__ == "__main__":
    main()
