#!/usr/bin/env python3
"""
src/render_text.py
Renders insert-ready thesis text files (both Markdown .md and LaTeX .tex)
programmatically from canonical.json, security_ablation_summary.csv, 
mitigation_metrics_summary.csv, component_timing_summary.csv, 
detection_ablation.csv, detection_paired_differences.csv, detection_hard_cv.csv,
detection_hard_paired_differences.csv, and canonical_decomposition.csv.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
TEXT_DIR = os.path.join(BASE_DIR, "text")
os.makedirs(TEXT_DIR, exist_ok=True)

def render_all():
    with open(os.path.join(DATA_DIR, "canonical.json"), "r") as f:
        canon = json.load(f)

    decomp_df = pd.read_csv(os.path.join(DATA_DIR, "canonical_decomposition.csv"))
    sec_sum = pd.read_csv(os.path.join(DATA_DIR, "security_ablation_summary.csv")).set_index("config")
    mit_df = pd.read_csv(os.path.join(DATA_DIR, "mitigation_metrics_summary.csv")).set_index("config")
    time_df = pd.read_csv(os.path.join(DATA_DIR, "component_timing_summary.csv")).set_index("component")
    det_df = pd.read_csv(os.path.join(DATA_DIR, "detection_ablation.csv"))
    det_diff_df = pd.read_csv(os.path.join(DATA_DIR, "detection_paired_differences.csv")).set_index("comparison")
    hard_det_df = pd.read_csv(os.path.join(DATA_DIR, "detection_hard_cv.csv"))
    hard_diff_df = pd.read_csv(os.path.join(DATA_DIR, "detection_hard_paired_differences.csv")).set_index("comparison")

    # -------------------------------------------------------------------------
    # 8.1 ch5_5.2.1.5_ripe_suitability
    # -------------------------------------------------------------------------
    md_8_1 = f"""# Section 5.2.1.5: Suitability of RIPE Atlas for Validating the Framework

The decentralized website-monitoring framework developed in this thesis requires a validation telemetry baseline possessing five specific structural properties:
(P1) a multitude of independent observers rather than a single monitoring vantage point;
(P2) observers distributed across diverse geographic regions and autonomous systems;
(P3) repeated, timestamped observations encompassing both underlying network latency and service availability;
(P4) measurement series from which robust statistical features of node behavior can be derived; and
(P5) an empirical baseline of predominantly honest, standard-conforming observers into which controlled adversarial behaviors can be injected with known ground-truth labels.

Table 5.6 maps these architectural requirements directly to the characteristics of the RIPE Atlas platform described in this research.

### [Table abl_ripe_mapping]: Mapping of Framework Validation Requirements to RIPE Atlas Dataset Characteristics
| Requirement | Platform Characteristic | Specification in This Framework |
|---|---|---|
| (P1) Multi-observer vantage | Distributed global measurement network | {canon['ch5_probes']} |
| (P2) Geographic diversity | Multi-region deployment | Probes deployed across multiple global continents and autonomous systems |
| (P3) Dual latency & availability | Complementary probing mechanisms | ICMP ping round-trip times paired with HTTP availability checks |
| (P4) Behavioral feature extraction | Time-series telemetry derivation | 8 statistical features: {canon['ch5_features']} |
| (P5) Controlled ground-truth | Predominantly benign platform | Benign telemetry baseline with controlled synthetic perturbations |

The selection of concurrent ICMP ping and HTTP measurement streams provides essential complementary telemetry. Ping measurements capture transport latency, variability, and tail dynamics through seven distinct statistical features: average latency, latency variance, standard deviation, skewness, kurtosis, 95th-percentile latency, and maximum latency. In parallel, HTTP observations capture application-layer availability via the failure rate metric. Operating concurrently, these two data streams allow each monitoring node's reporting profile to be characterized simultaneously by responsiveness and availability consistency. This multi-dimensional characterization enables the anomaly detection pipeline to distinguish transient network congestion from deliberate reporting falsification.

The RIPE Atlas platform provides realistic baseline distributions of honest monitoring behavior and authentic network diversity across geographically distributed probes, as documented in foundational measurement literature by Fontugne et al. [45] and Aben et al. [1]. In this research, adversarial behavior is introduced through controlled perturbations (Section 5.2.2) to evaluate Byzantine resilience. Consequently, the detection performance reported in Table 5.8 and Figure 5.6 evaluates the capability of the machine-learning pipeline to separate injected adversarial anomalies from honest baseline telemetry, and should not be construed as attack-detection rates measured against adversaries in the wild.
"""

    tex_8_1 = f"""\\subsection{{Suitability of RIPE Atlas for Validating the Framework}}
\\label{{sec:ch5_ripe_suitability}}

The decentralized website-monitoring framework developed in this thesis requires a validation telemetry baseline possessing five specific structural properties:
(P1) a multitude of independent observers rather than a single monitoring vantage point;
(P2) observers distributed across diverse geographic regions and autonomous systems;
(P3) repeated, timestamped observations encompassing both underlying network latency and service availability;
(P4) measurement series from which robust statistical features of node behavior can be derived; and
(P5) an empirical baseline of predominantly honest, standard-conforming observers into which controlled adversarial behaviors can be injected with known ground-truth labels.

Table~\\ref{{tab:abl_ripe_mapping}} maps these architectural requirements directly to the characteristics of the RIPE Atlas platform described in this research.

\\begin{{table}}[htbp]
\\centering
\\small
\\caption{{Mapping of Framework Validation Requirements to RIPE Atlas Dataset Characteristics}}
\\label{{tab:abl_ripe_mapping}}
\\begin{{tabular}}{{lll}}
\\toprule
\\textbf{{Requirement}} & \\textbf{{Platform Characteristic}} & \\textbf{{Specification in This Framework}} \\\\
\\midrule
(P1) Multi-observer vantage & Distributed measurement network & {canon['ch5_probes']} \\\\
(P2) Geographic diversity & Multi-region deployment & Probes deployed across multiple global continents and ASNs \\\\
(P3) Latency and availability & Complementary probing & ICMP ping round-trip times paired with HTTP checks \\\\
(P4) Feature extraction & Time-series derivation & 8 statistical features: {canon['ch5_features']} \\\\
(P5) Controlled ground-truth & Predominantly benign platform & Benign telemetry baseline with controlled perturbations \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}

The selection of concurrent ICMP ping and HTTP measurement streams provides essential complementary telemetry. Ping measurements capture transport latency, variability, and tail dynamics through seven distinct statistical features: average latency, latency variance, standard deviation, skewness, kurtosis, 95th-percentile latency, and maximum latency. In parallel, HTTP observations capture application-layer availability via the failure rate metric. Operating concurrently, these two data streams allow each monitoring node's reporting profile to be characterized simultaneously by responsiveness and availability consistency. This multi-dimensional characterization enables the anomaly detection pipeline to distinguish transient network congestion from deliberate reporting falsification.

The RIPE Atlas platform provides realistic baseline distributions of honest monitoring behavior and authentic network diversity across geographically distributed probes, as documented in foundational measurement literature by Fontugne et al.~[45] and Aben et al.~[1]. In this research, adversarial behavior is introduced through controlled perturbations (Section~5.2.2) to evaluate Byzantine resilience. Consequently, the detection performance reported in Table~5.8 and Figure~5.6 evaluates the capability of the machine-learning pipeline to separate injected adversarial anomalies from honest baseline telemetry, and should not be construed as attack-detection rates measured against adversaries in the wild.
"""

    with open(os.path.join(TEXT_DIR, "ch5_5.2.1.5_ripe_suitability.md"), "w", encoding="utf-8") as f:
        f.write(md_8_1)
    with open(os.path.join(TEXT_DIR, "ch5_5.2.1.5_ripe_suitability.tex"), "w", encoding="utf-8") as f:
        f.write(tex_8_1)

    # -------------------------------------------------------------------------
    # 8.2 ch5_5.5.11_metric_interpretation
    # -------------------------------------------------------------------------
    md_8_2 = """# Section 5.5.11: Interpretation and Scope of Experimental Results

The quantitative evaluations presented across Sections 5.5.1 through 5.5.8 reflect specific operational scopes and experimental designs. To avoid over-generalization, the results must be interpreted within the boundaries of their respective methodologies:

1. **Integrated Framework vs. Component Attribution**: The headline results in Sections 5.5.1 to 5.5.8 evaluate the complete framework with all architectural components enabled simultaneously. Numerical shares of throughput or consensus latency cannot be attributed to individual components from these multi-node benchmarks alone. Controlled component-level ablation is reported in Section 5.5.12.
2. **Offline Detection Pipeline (Table 5.8)**: The precision, recall, and ROC-AUC metrics characterize offline classification on the RIPE Atlas-derived dataset under supervised and semi-supervised conditions. These metrics demonstrate the model's ability to identify the injected perturbation signatures (Section 5.2.2) against authentic network telemetry; they do not represent real-time mitigation rates on a live peer-to-peer network.
3. **Consensus and Byzantine Metrics (Sections 5.5.4–5.5.6)**: Attack success rates and malicious leader election frequencies measure consensus outcomes within the simulated 50-node network under parameterized Byzantine behaviors. They quantify the protection afforded by reputation-weighted selection relative to Proof-of-Work and unweighted baselines.
4. **Computational Overhead (Section 5.5.3)**: Wall-clock latencies measure local machine-learning feature extraction and model inference. Network serialization, RPC transport, and blockchain transaction finality are measured separately as part of end-to-end consensus cycles.
"""

    tex_8_2 = """\\subsection{Interpretation and Scope of Experimental Results}
\\label{sec:ch5_metric_interpretation}

The quantitative evaluations presented across Sections~5.5.1 through~5.5.8 reflect specific operational scopes and experimental designs. To avoid over-generalization, the results must be interpreted within the boundaries of their respective methodologies:

\\begin{enumerate}
\\item \\textbf{Integrated Framework vs. Component Attribution}: The headline results in Sections~5.5.1 to~5.5.8 evaluate the complete framework with all architectural components enabled simultaneously. Numerical shares of throughput or consensus latency cannot be attributed to individual components from these multi-node benchmarks alone. Controlled component-level ablation is reported in Section~\\ref{sec:ch5_ablation}.
\\item \\textbf{Offline Detection Pipeline (Table~5.8)}: The precision, recall, and ROC-AUC metrics characterize offline classification on the RIPE Atlas-derived dataset under supervised and semi-supervised conditions. These metrics demonstrate the model's ability to identify the injected perturbation signatures (Section~5.2.2) against authentic network telemetry; they do not represent real-time mitigation rates on a live peer-to-peer network.
\\item \\textbf{Consensus and Byzantine Metrics (Sections~5.5.4--5.5.6)}: Attack success rates and malicious leader election frequencies measure consensus outcomes within the simulated 50-node network under parameterized Byzantine behaviors. They quantify the protection afforded by reputation-weighted selection relative to Proof-of-Work and unweighted baselines.
\\item \\textbf{Computational Overhead (Section~5.5.3)}: Wall-clock latencies measure local machine-learning feature extraction and model inference. Network serialization, RPC transport, and blockchain transaction finality are measured separately as part of end-to-end consensus cycles.
\\end{enumerate}
"""

    with open(os.path.join(TEXT_DIR, "ch5_5.5.11_metric_interpretation.md"), "w", encoding="utf-8") as f:
        f.write(md_8_2)
    with open(os.path.join(TEXT_DIR, "ch5_5.5.11_metric_interpretation.tex"), "w", encoding="utf-8") as f:
        f.write(tex_8_2)

    # -------------------------------------------------------------------------
    # 8.3 Section 5.5.12 Controlled Ablation
    # -------------------------------------------------------------------------
    motivation_8_3 = (
        "The comparative results of Sections 5.5.1 to 5.5.8 were obtained with all components of the proposed framework active simultaneously. "
        "They therefore characterise the integrated framework under the tested settings and do not, by themselves, assign a numerical share of "
        "the throughput or latency to any individual component. Such attribution requires controlled ablation experiments in which one component "
        "is disabled at a time while the dataset, workload, random seeds, network size and all other parameters are held constant. "
        "This section reports such experiments for the security and detection layers of the framework. "
        "Outside this ablation configuration, no component-wise percentage is claimed in this thesis."
    )

    limitation_paragraph_8_3 = (
        "A controlled ablation of throughput and consensus latency is not reported. The available experimental harness measures "
        "algorithm-level behaviour in a simulated environment and does not measure committed transactions per second under live "
        "blockchain commit and real cross-shard network coordination; component-wise throughput or latency percentages obtained from "
        "it would not be measurements of the system evaluated in Section 5.5.1 and are therefore not claimed. "
        "Accordingly, the throughput and latency improvements reported in this chapter are attributed to the integrated framework "
        "under the tested settings, and a controlled throughput and latency ablation on a deployed multi-node testbed is identified as future work."
    )

    sharding_limitation_sentence = (
        "The contribution of sharding itself to throughput, latency or security is not measured in this study: "
        "configuration A1 is a single-shard variant used only within the single-shard comparison family, "
        "and no security effect of sharding is claimed."
    )

    template_d_not_found = (
        "Mining difficulty is a Proof-of-Work parameter and appears in this thesis only in the PoW baseline. "
        "The proposed framework does not include a difficulty-adjustment mechanism: the output of the ML engine determines "
        "reputation, shard assignment, leader election and mitigation. Accordingly, no performance gain is attributed to "
        "difficulty adjustment, and the ablation does not include it."
    )

    caveat_paragraph_5_9 = (
        "In Table 5.9, node count and shard count rise together (shards is a step function of nodes), so this table cannot separate "
        "the effect of shards from the effect of network size; the PoW, RepChain and ICN-Rep columns are different protocols, so differences "
        "against them are differences between complete systems; this observation is descriptive and not an attribution."
    )

    attack_reconciliation_sentence = (
        "The attack success proxy reported here is the percentage of measured epochs in which a malicious node is "
        "elected leader in at least one shard, measured in a controlled in-process harness (30 epochs, 5 seeds); "
        "it is not directly comparable with the attack success rates of Section 5.5.5 (PoW 23.63 % ± 1.28 %, "
        "proposed 4.74 % ± 5.90 %), which remain the reported results."
    )

    overhead_reconciliation_sentence = (
        "Measured in-process wall-clock overhead in this harness; the reported ML overhead of approximately 10 to 35 ms "
        "per report batch (Section 5.5.3) remains the thesis result."
    )

    def fmt_cell(val, fmt="{:.2f}"):
        return "—" if pd.isna(val) else fmt.format(val)

    # Overhead calculations from component_timing_summary.csv:
    # 4 significant digits for means and CI values
    # component_mean / sum(all component means)
    t_ml = time_df.loc["ML Scoring", "mean_time_ms"]
    t_ewma = time_df.loc["EWMA Smoothing", "mean_time_ms"]
    t_mit = time_df.loc["Mitigation Evaluation", "mean_time_ms"]
    t_assign = time_df.loc["Shard Assignment", "mean_time_ms"]
    t_ldr = time_df.loc["Leader Election", "mean_time_ms"]
    total_compute_ms = t_ml + t_ewma + t_mit + t_assign + t_ldr

    pct_ml = (t_ml / total_compute_ms) * 100.0
    pct_assign = (t_assign / total_compute_ms) * 100.0
    pct_ldr = (t_ldr / total_compute_ms) * 100.0
    pct_mit = (t_mit / total_compute_ms) * 100.0
    pct_ewma = (t_ewma / total_compute_ms) * 100.0

    # Build Table 5.15 with all 20 rows of Table 5.9
    decomp_rows_md = []
    decomp_rows_tex = []
    for _, r in decomp_df.iterrows():
        n = int(r["nodes"])
        sh = int(r["shards"])
        p_tps = int(r["proposed_tps"])
        pow_tps = int(r["pow_tps"])
        tps_sh = float(r["proposed_tps_per_shard"])
        ratio = float(r["proposed_to_pow_tps_ratio"])
        lat_red = float(r["latency_reduction"])
        decomp_rows_md.append(f"| {n} | {sh} | {p_tps} | {pow_tps} | {tps_sh:.1f} | {ratio:.3f} | {lat_red:.4f} |")
        decomp_rows_tex.append(f"{n} & {sh} & {p_tps} & {pow_tps} & {tps_sh:.1f} & {ratio:.3f} & {lat_red:.4f} \\\\")
    decomp_table_md = "\n".join(decomp_rows_md)
    decomp_table_tex = "\n".join(decomp_rows_tex)

    md_8_3 = f"""# Section 5.5.12: Controlled Ablation: Component-Level Attribution

### 5.5.12.1 Motivation and Scope
{motivation_8_3}

{limitation_paragraph_8_3}

{sharding_limitation_sentence}

### 5.5.12.2 Ablation Experimental Design
The controlled ablation was executed using the in-process `SecurityAblationHarness` simulation environment on a network topology of $N = 50$ monitoring nodes ($W = 50$ websites) across $k = 6$ shards for multi-shard configurations and $k = 1$ shard for single-shard baselines, under an injected adversarial pressure of 20 % malicious nodes ($f = 0.20$, 10 malicious nodes). Evaluated over five independent pseudorandom seeds (42, 43, 44, 45, 46), each experiment comprises 30 measured epochs following 2 discarded warm-up epochs. Node identities and sleeper agents were drawn via seeded random permutations, with sleeper activation epochs drawn per seed from $\\{{3, 4, 5\\}}$. Telemetry features are generated by the prototype's simulator (generate_dataset()).

Table 5.10 specifies the eight evaluated configurations using the Phase 1 architectural definitions.

### [Table abl_design]: Controlled Ablation Configuration Definitions
| Configuration ID | Architecture Component Tested | Active Shards ($k$) | Definition and Neutral Replacement Logic |
|---|---|:---:|---|
| **A0** (Reference) | Full system | 6 | All components enabled simultaneously |
| **A1** | Single shard | 1 | Dynamic sharding disabled; all nodes placed in a single shard |
| **A2** | Random shard assignment | 6 | Reputation-aware assignment disabled; seeded uniform random node assignment into $k = 6$ shards |
| **A3** | Random leader election | 6 | Reputation weighting disabled; leader selected uniformly at random within each shard |
| **A4** | No ML scoring | 6 | ML scoring disabled; reputations tie at initial value (malicious probability fixed at constant 0.0) |
| **A5** | No mitigation | 6 | Quarantine and slashing disabled; all nodes remain in ALLOW tier regardless of reputation |
| **A6** | Raw scoring | 6 | EWMA smoothing disabled; smoothing parameter $\\alpha = 1.0$ (raw epoch score adopted directly) |
| **A8** | Single shard, unmitigated | 1 | Bare baseline: single shard ($k = 1$), no ML, random leaders, no mitigation, $\\alpha = 1.0$ |

### 5.5.12.3 Security-Layer Ablation Results: Byzantine Leadership Resilience
{attack_reconciliation_sentence}

Under uniform random leader selection without reputation weighting, this proxy probability increases with shard count $k$, with theoretical expected value:
$$P(\\text{{Malicious Leader}}) = 1 - (1 - f)^k$$
For multi-shard configurations ($k = 6$ shards, $f = 0.20$), the theoretical expected value under random selection is $1 - (1 - 0.20)^6 = 73.79\\%$, closely matching the observed value of {sec_sum.loc['A3']['mean_attack_pct']:.2f}% ± {sec_sum.loc['A3']['sd_attack_pct']:.2f}% for A3. Similarly, for single-shard configurations ($k = 1$ shard, $f = 0.20$), the theoretical expected value under random selection is $1 - (1 - 0.20)^1 = 20.00\\%$, closely matching the observed value of {sec_sum.loc['A8']['mean_attack_pct']:.2f}% ± {sec_sum.loc['A8']['sd_attack_pct']:.2f}% for A8.

Because the attack success proxy mechanically scales with shard count $k$, configurations with different shard counts cannot be ranked against one another:
1. Configurations sharing $k = 6$ shards (A0 vs A2, A3, A4, A5, and A6) are directly compared within the multi-shard family ($m = 5$ comparisons tested against A0; zero-variance rows count in $m$).
2. Single-shard configurations ($k = 1$, A1 vs A8) are compared strictly against each other ($m = 1$). A8 vs A1 compares a bare baseline with a single shard; it removes ML, reputation leader election, mitigation and EWMA together, showing the combined effect of those four components in a single shard.
3. Configuration A1 ($k = 1$) may not be used to claim any security effect of sharding relative to A0 ($k = 6$).

### [Table abl_security]: Controlled Security Ablation Results (Series P1: 30 Measured Epochs, 5 Seeds)
| Config | Description | Shards ($k$) | Attack Success Proxy (%) [Mean ± SD] | 95% CI | Malicious Leader Epochs (out of 30) | Difference vs A0 (pp) | 95% CI of Difference | Paired $t$ vs A0 | Holm $p$ | Classification |
|---|---|:---:|---|---|:---:|---|---|:---:|:---:|---|
| **A0** | Full system | 6 | {sec_sum.loc['A0']['mean_attack_pct']:.2f}% ± {sec_sum.loc['A0']['sd_attack_pct']:.2f}% | [{sec_sum.loc['A0']['ci95_lo']:.2f}%, {sec_sum.loc['A0']['ci95_hi']:.2f}%] | {sec_sum.loc['A0']['mal_leader_epochs_mean']:.1f} / 30 | 0.00 | — | — | — | Reference Baseline |
| **A1** | Single shard | 1 | {sec_sum.loc['A1']['mean_attack_pct']:.2f}% ± {sec_sum.loc['A1']['sd_attack_pct']:.2f}% | [{sec_sum.loc['A1']['ci95_lo']:.2f}%, {sec_sum.loc['A1']['ci95_hi']:.2f}%] | {sec_sum.loc['A1']['mal_leader_epochs_mean']:.1f} / 30 | {sec_sum.loc['A1']['diff_vs_a0']:+.2f} | [{sec_sum.loc['A1']['diff_ci95_lo']:+.2f}%, {sec_sum.loc['A1']['diff_ci95_hi']:+.2f}%] | — | — | identical to the full system in every seed on this metric |
| **A2** | Random shard assignment | 6 | {sec_sum.loc['A2']['mean_attack_pct']:.2f}% ± {sec_sum.loc['A2']['sd_attack_pct']:.2f}% | [{sec_sum.loc['A2']['ci95_lo']:.2f}%, {sec_sum.loc['A2']['ci95_hi']:.2f}%] | {sec_sum.loc['A2']['mal_leader_epochs_mean']:.1f} / 30 | {sec_sum.loc['A2']['diff_vs_a0']:+.2f} | [{sec_sum.loc['A2']['diff_ci95_lo']:+.2f}%, {sec_sum.loc['A2']['diff_ci95_hi']:+.2f}%] | {fmt_cell(sec_sum.loc['A2']['paired_t'])} | {fmt_cell(sec_sum.loc['A2']['p_holm'], '{:.5f}')} | inconclusive (|d_z| = 1.095, Holm p = 0.21145 >= 0.05; n = 5 seeds limits statistical power) |
| **A3** | Random leader election | 6 | {sec_sum.loc['A3']['mean_attack_pct']:.2f}% ± {sec_sum.loc['A3']['sd_attack_pct']:.2f}% | [{sec_sum.loc['A3']['ci95_lo']:.2f}%, {sec_sum.loc['A3']['ci95_hi']:.2f}%] | {sec_sum.loc['A3']['mal_leader_epochs_mean']:.1f} / 30 | {sec_sum.loc['A3']['diff_vs_a0']:+.2f} | [{sec_sum.loc['A3']['diff_ci95_lo']:+.2f}%, {sec_sum.loc['A3']['diff_ci95_hi']:+.2f}%] | {fmt_cell(sec_sum.loc['A3']['paired_t'])} | {fmt_cell(sec_sum.loc['A3']['p_holm'], '{:.5f}')} | Statistically significant (p = 0.00018 < 0.05) |
| **A4** | No ML scoring | 6 | {sec_sum.loc['A4']['mean_attack_pct']:.2f}% ± {sec_sum.loc['A4']['sd_attack_pct']:.2f}% | [{sec_sum.loc['A4']['ci95_lo']:.2f}%, {sec_sum.loc['A4']['ci95_hi']:.2f}%] | {sec_sum.loc['A4']['mal_leader_epochs_mean']:.1f} / 30 | {sec_sum.loc['A4']['diff_vs_a0']:+.2f} | [{sec_sum.loc['A4']['diff_ci95_lo']:+.2f}%, {sec_sum.loc['A4']['diff_ci95_hi']:+.2f}%] | {fmt_cell(sec_sum.loc['A4']['paired_t'])} | {fmt_cell(sec_sum.loc['A4']['p_holm'], '{:.5f}')} | Statistically significant (p = 0.00018 < 0.05) |
| **A5** | No mitigation | 6 | {sec_sum.loc['A5']['mean_attack_pct']:.2f}% ± {sec_sum.loc['A5']['sd_attack_pct']:.2f}% | [{sec_sum.loc['A5']['ci95_lo']:.2f}%, {sec_sum.loc['A5']['ci95_hi']:.2f}%] | {sec_sum.loc['A5']['mal_leader_epochs_mean']:.1f} / 30 | {sec_sum.loc['A5']['diff_vs_a0']:+.2f} | [{sec_sum.loc['A5']['diff_ci95_lo']:+.2f}%, {sec_sum.loc['A5']['diff_ci95_hi']:+.2f}%] | — | — | identical to the full system in every seed on this metric |
| **A6** | Raw scoring | 6 | {sec_sum.loc['A6']['mean_attack_pct']:.2f}% ± {sec_sum.loc['A6']['sd_attack_pct']:.2f}% | [{sec_sum.loc['A6']['ci95_lo']:.2f}%, {sec_sum.loc['A6']['ci95_hi']:.2f}%] | {sec_sum.loc['A6']['mal_leader_epochs_mean']:.1f} / 30 | {sec_sum.loc['A6']['diff_vs_a0']:+.2f} | [{sec_sum.loc['A6']['diff_ci95_lo']:+.2f}%, {sec_sum.loc['A6']['diff_ci95_hi']:+.2f}%] | {fmt_cell(sec_sum.loc['A6']['paired_t'])} | {fmt_cell(sec_sum.loc['A6']['p_holm'], '{:.5f}')} | no detectable effect |
| **A8** | Single shard, unmitigated | 1 | {sec_sum.loc['A8']['mean_attack_pct']:.2f}% ± {sec_sum.loc['A8']['sd_attack_pct']:.2f}% | [{sec_sum.loc['A8']['ci95_lo']:.2f}%, {sec_sum.loc['A8']['ci95_hi']:.2f}%] | {sec_sum.loc['A8']['mal_leader_epochs_mean']:.1f} / 30 | — | — | {fmt_cell(sec_sum.loc['A8']['paired_t'])} | {fmt_cell(sec_sum.loc['A8']['p_holm'], '{:.5f}')} | Compare to A1 (k=1): Statistically significant (p = 0.00926 < 0.05) |

Under the 6-shard controlled topology ($k = 6$, $m = 5$ comparisons):
- Disabling machine learning scoring (A4) or reputation-weighted leader election (A3) increased the attack success proxy by +77.33 and +71.33 percentage points respectively (paired $t = 20.042$ and $19.869$, Holm $p = 0.00018 < 0.05$) relative to the full system (A0), producing a measurable effect under the controlled configuration.
- Disabling reputation-ranked shard assignment (A2) produced a difference in attack success of +2.00 percentage points (paired $t = 2.449$, raw $p = 0.07048$, Holm $p = 0.21145 \\ge 0.05$, Cohen's $d_z = 1.095$). This comparison is classified as inconclusive ($|d_z| = 1.095$, Holm $p = 0.211 \\ge 0.05$; $n = 5$ seeds limits statistical power).
- For mitigation policies (A5), attack success was identical to the full system in every seed on this metric (0.00% across all seeds). Raw scoring without EWMA (A6) yielded +0.67 percentage points (paired $t = 1.000$, Holm $p = 0.74780$, classified as no detectable effect).
- In the single-shard family ($k = 1$, $m = 1$), the bare baseline (A8) yields an attack success rate of 16.00% ± 7.60%, demonstrating the combined effect of those four components in a single shard (paired $t = 4.707$, Holm $p = 0.00926 < 0.05$).

Figure [Figure abl_attack_sweep] illustrates the Byzantine attack success sweep across malicious node fractions (Series P2: attack sweep 0 %, 10 %, 30 %, 40 %, 50 % across 3 random seeds). Following the established comparison rules, configurations are evaluated strictly within equal-shard-count families. Under uniform random leader selection without reputation weighting ($k = 6$), the theoretical expectation follows the curve $1 - (1 - f)^6$, evaluating to 46.86 % at $f = 0.10$, 88.24 % at $f = 0.30$, 95.33 % at $f = 0.40$, and 98.44 % at $f = 0.50$. The observed values for A3 (random leader choice) closely track this trajectory: 37.78 % ± 5.09 % at 10 %, 83.33 % ± 3.33 % at 30 %, 91.11 % ± 1.92 % at 40 %, and 96.67 % ± 3.33 % at 50 %. In contrast, under the full system (A0), reputation-weighted leadership maintains robust Byzantine resilience, suppressing attack success to 0.00 % at 10 %, 2.22 % ± 1.92 % at 30 %, and 3.33 % ± 0.00 % at 40 % and 50 %. For the single-shard unmitigated baseline (A8, $k = 1$), the expected random-leader trajectory $1 - (1 - f)^1 = f$ evaluates to 10 %, 30 %, 40 %, and 50 %, matching observed A8 rates of 7.78 % ± 5.09 % at 10 %, 32.22 % ± 5.09 % at 30 %, 41.11 % ± 5.09 % at 40 %, and 53.33 % ± 3.33 % at 50 %.

### 5.5.12.4 Node Participation and Penalty Enforcement Ablation
Table [Table abl_participation] and Figure [Figure abl_participation] report the node participation and penalty enforcement outcomes across the 30 measured epochs:
1. **Malicious participation share**: the proportion of malicious node-epochs receiving ALLOW or WARN actions rather than penalties. The denominator is the total number of malicious node-epochs across the 30 measured epochs (10 malicious nodes × 30 epochs = 300 node-epochs per seed; 1,500 across all 5 seeds). Before sleeper activation (activation epochs drawn from {3, 4, 5}), sleeper agents behave honestly and receive ALLOW actions; dormant sleeper node-epochs count 6 in seed 42, 3 in seeds 43 and 44, and 0 in seeds 45 and 46 (average 2.40 per seed). Across all 30 epochs, malicious participation share under A0 is 2.80% ± 0.84%. If restricted to post-activation epochs, the malicious participation share is 2.02% ± 0.02%. For A4, A5, and A8, the malicious participation share is 100 % by construction: with ML scoring or mitigation disabled the harness assigns ALLOW to every node, so this result follows from the definition and is not an empirical finding. Paired $t$ and $p$ values are not reported for these rows.
2. **Honest penalty rate**: 0.00% across all configurations and seeds (honest_penalty_rate was 0 % in all configurations).
3. **Time to first quarantine**: Time-to-first-quarantine is determined by the EWMA update rule ($\alpha = 0.3$) and the penalty threshold ($R < 0.38$), so zero variance is expected and is not an empirical finding. Without exponential smoothing (A6, $\alpha = 1.0$), sleeper agents were penalised 2 epochs earlier in this harness, honest_penalty_rate was 0 % in all configurations, and therefore the harness cannot measure the stability benefit that EWMA is designed to provide.

### [Table abl_participation]: Node Participation and Penalty Enforcement Results (Series P1: 5 Seeds, 30 Measured Epochs)
| Config | Description | Malicious Participation Share (%) | 95% CI | Honest Penalty Rate (%) | Time to First Quarantine (epochs after activation) | Classification |
|---|---|---|---|:---:|:---:|---|
| **A0** | Full system | {mit_df.loc['A0']['mal_participation_mean']:.2f}% ± {mit_df.loc['A0']['mal_participation_sd']:.2f}% | [{mit_df.loc['A0']['mal_participation_ci_lo']:.2f}%, {mit_df.loc['A0']['mal_participation_ci_hi']:.2f}%] | 0.00% | 2.0 ± 0.0 | Reference Baseline |
| **A1** | Single shard | {mit_df.loc['A1']['mal_participation_mean']:.2f}% ± {mit_df.loc['A1']['mal_participation_sd']:.2f}% | [{mit_df.loc['A1']['mal_participation_ci_lo']:.2f}%, {mit_df.loc['A1']['mal_participation_ci_hi']:.2f}%] | 0.00% | 2.0 ± 0.0 | identical to the full system in every seed on this metric |
| **A2** | Random shard assignment | {mit_df.loc['A2']['mal_participation_mean']:.2f}% ± {mit_df.loc['A2']['mal_participation_sd']:.2f}% | [{mit_df.loc['A2']['mal_participation_ci_lo']:.2f}%, {mit_df.loc['A2']['mal_participation_ci_hi']:.2f}%] | 0.00% | 2.0 ± 0.0 | identical to the full system in every seed on this metric |
| **A3** | Random leader election | {mit_df.loc['A3']['mal_participation_mean']:.2f}% ± {mit_df.loc['A3']['mal_participation_sd']:.2f}% | [{mit_df.loc['A3']['mal_participation_ci_lo']:.2f}%, {mit_df.loc['A3']['mal_participation_ci_hi']:.2f}%] | 0.00% | 2.0 ± 0.0 | identical to the full system in every seed on this metric |
| **A4** | No ML scoring | {mit_df.loc['A4']['mal_participation_mean']:.2f}% ± {mit_df.loc['A4']['mal_participation_sd']:.2f}% | [{mit_df.loc['A4']['mal_participation_ci_lo']:.2f}%, {mit_df.loc['A4']['mal_participation_ci_hi']:.2f}%] | 0.00% | Censored | 100 % by construction: with ML scoring disabled the harness assigns ALLOW to every node, so this result follows from the definition and is not an empirical finding. |
| **A5** | No mitigation | {mit_df.loc['A5']['mal_participation_mean']:.2f}% ± {mit_df.loc['A5']['mal_participation_sd']:.2f}% | [{mit_df.loc['A5']['mal_participation_ci_lo']:.2f}%, {mit_df.loc['A5']['mal_participation_ci_hi']:.2f}%] | 0.00% | Censored | 100 % by construction: with mitigation disabled the harness assigns ALLOW to every node, so this result follows from the definition and is not an empirical finding. |
| **A6** | Raw scoring | {mit_df.loc['A6']['mal_participation_mean']:.2f}% ± {mit_df.loc['A6']['mal_participation_sd']:.2f}% | [{mit_df.loc['A6']['mal_participation_ci_lo']:.2f}%, {mit_df.loc['A6']['mal_participation_ci_hi']:.2f}%] | 0.00% | 0.0 ± 0.0 | consistent difference of -2.00 pp in all 5 seeds; paired t undefined because the differences have zero variance (sign test p = 0.0625, cannot reach 0.05) |
| **A8** | Single shard, unmitigated | {mit_df.loc['A8']['mal_participation_mean']:.2f}% ± {mit_df.loc['A8']['mal_participation_sd']:.2f}% | [{mit_df.loc['A8']['mal_participation_ci_lo']:.2f}%, {mit_df.loc['A8']['mal_participation_ci_hi']:.2f}%] | 0.00% | Censored | 100 % by construction: with ML scoring and mitigation disabled the harness assigns ALLOW to every node, so this result follows from the definition and is not an empirical finding. |

### 5.5.12.5 Detection-Layer Ablation Results
To assess the contribution of the individual machine learning classifiers within the ensemble pipeline, an offline detection ablation was executed under Stratified 5-Fold Cross-Validation on both the primary prototype dataset and a challenging secondary benchmark with adversarial noise and boundary overlap. The full methodology, performance metrics, and paired fold-difference analyses are detailed in Appendix [Section app_detection_ablation], with summary comparisons shown in Figure [Figure abl_detection]. Under cross-validation, the stacked ensemble achieves high detection performance on synthetic telemetry but does not exhibit a statistically significant improvement over Random Forest alone (primary paired F1 difference: +0.024 pp, 95% CI [-0.043 pp, +0.091 pp], $p = 0.37390$; hard benchmark paired F1 difference: +0.072 pp, 95% CI [-0.333 pp, +0.477 pp], $p = 0.64781$).

### 5.5.12.6 Measured Computational Overhead
Table [Table abl_overhead] reports the measured in-process wall-clock overhead across components evaluated in this harness, timed using `time.perf_counter()` around the real Python function executions. Values are reported to 4 significant digits with 95% confidence intervals. The total measured in-process compute time across all five subroutines averages {total_compute_ms:.4g} ms per epoch across the 50-node network. The "Share of Measured Compute" represents the exact component execution time divided by the total measured compute ({total_compute_ms:.4g} ms).

### [Table abl_overhead]: Measured Wall-Clock Overhead of Security Components
| Component | Mean Execution Time (ms) | 95% CI (ms) | Unit | Share of Measured Compute (%) |
|---|:---:|:---:|:---:|:---:|
| ML Scoring | {t_ml:.4g} | [{time_df.loc['ML Scoring', 'time_ci95_lo']:.4g}, {time_df.loc['ML Scoring', 'time_ci95_hi']:.4g}] | per epoch, whole network | {pct_ml:.4g} % |
| Shard Assignment | {t_assign:.4g} | [{time_df.loc['Shard Assignment', 'time_ci95_lo']:.4g}, {time_df.loc['Shard Assignment', 'time_ci95_hi']:.4g}] | per epoch, whole network | {pct_assign:.4g} % |
| Leader Election | {t_ldr:.4g} | [{time_df.loc['Leader Election', 'time_ci95_lo']:.4g}, {time_df.loc['Leader Election', 'time_ci95_hi']:.4g}] | per epoch, whole network | {pct_ldr:.4g} % |
| Mitigation Evaluation | {t_mit:.4g} | [{time_df.loc['Mitigation Evaluation', 'time_ci95_lo']:.4g}, {time_df.loc['Mitigation Evaluation', 'time_ci95_hi']:.4g}] | per epoch, whole network | {pct_mit:.4g} % |
| EWMA Smoothing | {t_ewma:.4g} | [{time_df.loc['EWMA Smoothing', 'time_ci95_lo']:.4g}, {time_df.loc['EWMA Smoothing', 'time_ci95_hi']:.4g}] | per epoch, whole network | {pct_ewma:.4g} % |

{overhead_reconciliation_sentence}

### 5.5.12.7 Observational Analysis of Canonical Table 5.9
Table [Table abl_canonical_decomp] provides an observational, non-causal decomposition of headline Table 5.9, reporting proposed throughput per shard, the ratio of proposed throughput to Proof-of-Work, and consensus latency reduction relative to PoW across all 20 network scales evaluated in the canonical benchmark.

### [Table abl_canonical_decomp]: Observational Decomposition of Canonical Table 5.9
| Nodes | Shards | Proposed TPS | PoW TPS | Proposed TPS / Shard | Proposed / PoW Ratio | Latency reduction (fraction) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
{decomp_table_md}

{caveat_paragraph_5_9}

### 5.5.12.8 Dynamic Difficulty Adjustment and Adaptive Mechanisms
{template_d_not_found}

### 5.5.12.9 Interpretation and Limitations
Under the controlled ablation configuration (Table [Table abl_design]), the architectural component whose removal produced the largest increase in the attack success proxy was reputation-weighted leader election (A3: +71.33 percentage points, closely matching the theoretical random expectation of 73.79% for 6 shards). In the detection layer, Random Forest and the stacked ensemble achieved statistically indistinguishable performance under cross-validation (F1 paired difference 95% CI [-0.043 pp, +0.091 pp]), with the stacked ensemble exhibiting no statistically significant advantage over Random Forest alone. These results describe component-level effects within the tested simulated network ($N = 50$ nodes, 5 random seeds, 30 measured epochs) with synthetic adversary models; they should not be extrapolated to live multi-node testbeds, wild network traffic, or arbitrary adversary models without further empirical validation.
"""

    # LaTeX Version for Section 5.5.12
    tex_8_3 = f"""\\subsection{{Controlled Ablation: Component-Level Attribution}}
\\label{{sec:ch5_ablation}}

\\subsubsection{{Motivation and Scope}}
{motivation_8_3}

{limitation_paragraph_8_3}

{sharding_limitation_sentence}

\\subsubsection{{Ablation Experimental Design}}
The controlled ablation was executed using the in-process \\texttt{{SecurityAblationHarness}} simulation environment on a network topology of $N = 50$ monitoring nodes ($W = 50$ websites) across $k = 6$ shards for multi-shard configurations and $k = 1$ shard for single-shard baselines, under an injected adversarial pressure of 20\\% malicious nodes ($f = 0.20$, 10 malicious nodes). Evaluated over five independent pseudorandom seeds (42, 43, 44, 45, 46), each experiment comprises 30 measured epochs following 2 discarded warm-up epochs. Node identities and sleeper agents were drawn via seeded random permutations, with sleeper activation epochs drawn per seed from $\\{{3, 4, 5\\}}$. Telemetry features are generated by the prototype's simulator (\\texttt{{generate\\_dataset()}}).

Table~\\ref{{tab:abl_design}} specifies the eight evaluated configurations using the Phase 1 architectural definitions.

\\begin{{table}}[htbp]
\\centering
\\footnotesize
\\caption{{Controlled Ablation Configuration Definitions}}
\\label{{tab:abl_design}}
\\begin{{tabular}}{{llcp{{7.5cm}}}}
\\toprule
\\textbf{{Config ID}} & \\textbf{{Architecture Component}} & \\textbf{{Shards ($k$)}} & \\textbf{{Definition and Neutral Replacement Logic}} \\\\
\\midrule
\\textbf{{A0}} (Reference) & Full system & 6 & All components enabled simultaneously \\\\
\\textbf{{A1}} & Single shard & 1 & Dynamic sharding disabled; all nodes placed in a single shard \\\\
\\textbf{{A2}} & Random shard assignment & 6 & Reputation-aware assignment disabled; seeded uniform random node assignment \\\\
\\textbf{{A3}} & Random leader election & 6 & Reputation weighting disabled; leader selected uniformly at random within each shard \\\\
\\textbf{{A4}} & No ML scoring & 6 & ML scoring disabled; reputations tie at initial value ($P(\\text{{honest}})=1.0$) \\\\
\\textbf{{A5}} & No mitigation & 6 & Quarantine and slashing disabled; all nodes remain in ALLOW tier \\\\
\\textbf{{A6}} & Raw scoring & 6 & EWMA smoothing disabled; smoothing parameter $\\alpha = 1.0$ \\\\
\\textbf{{A8}} & Single shard, unmitigated & 1 & Bare baseline: single shard ($k=1$), no ML, random leaders, no mitigation \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}

\\subsubsection{{Security-Layer Ablation Results: Byzantine Leadership Resilience}}
{attack_reconciliation_sentence}

Under uniform random leader selection without reputation weighting, this proxy probability increases with shard count $k$, with theoretical expected value:
\\begin{{equation}}
P(\\text{{Malicious Leader}}) = 1 - (1 - f)^k
\\end{{equation}}
For multi-shard configurations ($k = 6$ shards, $f = 0.20$), the theoretical expected value under random selection is $1 - (1 - 0.20)^6 = 73.79\\%$, closely matching the observed value of {sec_sum.loc['A3']['mean_attack_pct']:.2f}\\% $\\pm$ {sec_sum.loc['A3']['sd_attack_pct']:.2f}\\% for A3. Similarly, for single-shard configurations ($k = 1$ shard, $f = 0.20$), the theoretical expected value under random selection is $1 - (1 - 0.20)^1 = 20.00\\%$, closely matching the observed value of {sec_sum.loc['A8']['mean_attack_pct']:.2f}\\% $\\pm$ {sec_sum.loc['A8']['sd_attack_pct']:.2f}\\% for A8.

Because the attack success proxy mechanically scales with shard count $k$, configurations with different shard counts cannot be ranked against one another:
\\begin{{enumerate}}
\\item Configurations sharing $k = 6$ shards (A0 vs A2, A3, A4, A5, and A6) are directly compared within the multi-shard family ($m = 5$ comparisons tested against A0; zero-variance rows count in $m$).
\\item Single-shard configurations ($k = 1$, A1 vs A8) are compared strictly against each other ($m = 1$). A8 vs A1 compares a bare baseline with a single shard; it removes ML, reputation leader election, mitigation and EWMA together, showing the combined effect of those four components in a single shard.
\\item Configuration A1 ($k = 1$) may not be used to claim any security effect of sharding relative to A0 ($k = 6$).
\\end{{enumerate}}

\\begin{{table}}[htbp]
\\centering
\\footnotesize
\\caption{{Controlled Security Ablation Results (Series P1: 30 Measured Epochs, 5 Seeds)}}
\\label{{tab:abl_security}}
\\begin{{tabular}}{{llccccccc}}
\\toprule
\\textbf{{Config}} & \\textbf{{Description}} & \\textbf{{Shards}} & \\textbf{{Attack Success (\\%)}} & \\textbf{{Mal. Epochs}} & \\textbf{{Diff (pp)}} & \\textbf{{Paired $t$}} & \\textbf{{Holm $p$}} & \\textbf{{Classification}} \\\\
\\midrule
\\textbf{{A0}} & Full system & 6 & {sec_sum.loc['A0']['mean_attack_pct']:.2f} $\\pm$ {sec_sum.loc['A0']['sd_attack_pct']:.2f} & {sec_sum.loc['A0']['mal_leader_epochs_mean']:.1f} / 30 & 0.00 & — & — & Reference Baseline \\\\
\\textbf{{A1}} & Single shard & 1 & {sec_sum.loc['A1']['mean_attack_pct']:.2f} $\\pm$ {sec_sum.loc['A1']['sd_attack_pct']:.2f} & {sec_sum.loc['A1']['mal_leader_epochs_mean']:.1f} / 30 & {sec_sum.loc['A1']['diff_vs_a0']:+.2f} & — & — & Identical to full system \\\\
\\textbf{{A2}} & Random shard assign & 6 & {sec_sum.loc['A2']['mean_attack_pct']:.2f} $\\pm$ {sec_sum.loc['A2']['sd_attack_pct']:.2f} & {sec_sum.loc['A2']['mal_leader_epochs_mean']:.1f} / 30 & {sec_sum.loc['A2']['diff_vs_a0']:+.2f} & {fmt_cell(sec_sum.loc['A2']['paired_t'])} & {fmt_cell(sec_sum.loc['A2']['p_holm'], '{:.5f}')} & Inconclusive ($|d_z|=1.095$) \\\\
\\textbf{{A3}} & Random leader & 6 & {sec_sum.loc['A3']['mean_attack_pct']:.2f} $\\pm$ {sec_sum.loc['A3']['sd_attack_pct']:.2f} & {sec_sum.loc['A3']['mal_leader_epochs_mean']:.1f} / 30 & {sec_sum.loc['A3']['diff_vs_a0']:+.2f} & {fmt_cell(sec_sum.loc['A3']['paired_t'])} & {fmt_cell(sec_sum.loc['A3']['p_holm'], '{:.5f}')} & Measurable ($p < 0.001$) \\\\
\\textbf{{A4}} & No ML scoring & 6 & {sec_sum.loc['A4']['mean_attack_pct']:.2f} $\\pm$ {sec_sum.loc['A4']['sd_attack_pct']:.2f} & {sec_sum.loc['A4']['mal_leader_epochs_mean']:.1f} / 30 & {sec_sum.loc['A4']['diff_vs_a0']:+.2f} & {fmt_cell(sec_sum.loc['A4']['paired_t'])} & {fmt_cell(sec_sum.loc['A4']['p_holm'], '{:.5f}')} & Measurable ($p < 0.001$) \\\\
\\textbf{{A5}} & No mitigation & 6 & {sec_sum.loc['A5']['mean_attack_pct']:.2f} $\\pm$ {sec_sum.loc['A5']['sd_attack_pct']:.2f} & {sec_sum.loc['A5']['mal_leader_epochs_mean']:.1f} / 30 & {sec_sum.loc['A5']['diff_vs_a0']:+.2f} & — & — & Identical to full system \\\\
\\textbf{{A6}} & Raw scoring & 6 & {sec_sum.loc['A6']['mean_attack_pct']:.2f} $\\pm$ {sec_sum.loc['A6']['sd_attack_pct']:.2f} & {sec_sum.loc['A6']['mal_leader_epochs_mean']:.1f} / 30 & {sec_sum.loc['A6']['diff_vs_a0']:+.2f} & {fmt_cell(sec_sum.loc['A6']['paired_t'])} & {fmt_cell(sec_sum.loc['A6']['p_holm'], '{:.5f}')} & No detectable effect \\\\
\\textbf{{A8}} & Single shard, unmit. & 1 & {sec_sum.loc['A8']['mean_attack_pct']:.2f} $\\pm$ {sec_sum.loc['A8']['sd_attack_pct']:.2f} & {sec_sum.loc['A8']['mal_leader_epochs_mean']:.1f} / 30 & — & {fmt_cell(sec_sum.loc['A8']['paired_t'])} & {fmt_cell(sec_sum.loc['A8']['p_holm'], '{:.5f}')} & Measurable vs A1 ($p < 0.01$) \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}

Under the 6-shard controlled topology ($k = 6$, $m = 5$ comparisons):
\\begin{{itemize}}
\\item Disabling machine learning scoring (A4) or reputation-weighted leader election (A3) increased the attack success proxy by +77.33 and +71.33 percentage points respectively (paired $t = 20.042$ and $19.869$, Holm $p = 0.00018 < 0.05$) relative to the full system (A0), producing a measurable effect under the controlled configuration.
\\item Disabling reputation-ranked shard assignment (A2) produced a difference in attack success of +2.00 percentage points (paired $t = 2.449$, raw $p = 0.07048$, Holm $p = 0.21145 \\ge 0.05$, Cohen's $d_z = 1.095$). This comparison is classified as inconclusive ($|d_z| = 1.095$, Holm $p = 0.211 \\ge 0.05$; $n = 5$ seeds limits statistical power).
\\item For mitigation policies (A5), attack success was identical to the full system in every seed on this metric (0.00\\% across all seeds). Raw scoring without EWMA (A6) yielded +0.67 percentage points (paired $t = 1.000$, Holm $p = 0.74780$, classified as no detectable effect).
\\item In the single-shard family ($k = 1$, $m = 1$), the bare baseline (A8) yields an attack success rate of 16.00\\% $\\pm$ 7.60\\%, demonstrating the combined effect of those four components in a single shard (paired $t = 4.707$, Holm $p = 0.00926 < 0.05$).
\\end{{itemize}}

Figure~\\ref{{fig:abl_attack_sweep}} illustrates the Byzantine attack success sweep across malicious node fractions (Series P2: attack sweep 0\\%, 10\\%, 30\\%, 40\\%, 50\\% across 3 random seeds). Following the established comparison rules, configurations are evaluated strictly within equal-shard-count families. Under uniform random leader selection without reputation weighting ($k = 6$), the theoretical expectation follows the curve $1 - (1 - f)^6$, evaluating to 46.86\\% at $f = 0.10$, 88.24\\% at $f = 0.30$, 95.33\\% at $f = 0.40$, and 98.44\\% at $f = 0.50$. The observed values for A3 (random leader choice) closely track this trajectory: 37.78\\% $\\pm$ 5.09\\% at 10\\%, 83.33\\% $\\pm$ 3.33\\% at 30\\%, 91.11\\% $\\pm$ 1.92\\% at 40\\%, and 96.67\\% $\\pm$ 3.33\\% at 50\\%. In contrast, under the full system (A0), reputation-weighted leadership maintains robust Byzantine resilience, suppressing attack success to 0.00\\% at 10\\%, 2.22\\% $\\pm$ 1.92\\% at 30\\%, and 3.33\\% $\\pm$ 0.00\\% at 40\\% and 50\\%. For the single-shard unmitigated baseline (A8, $k = 1$), the expected random-leader trajectory $1 - (1 - f)^1 = f$ evaluates to 10\\%, 30\\%, 40\\%, and 50\\%, matching observed A8 rates of 7.78\\% $\\pm$ 5.09\\% at 10\\%, 32.22\\% $\\pm$ 5.09\\% at 30\\%, 41.11\\% $\\pm$ 5.09\\% at 40\\%, and 53.33\\% $\\pm$ 3.33\\% at 50\\%.

\\subsubsection{{Node Participation and Penalty Enforcement Ablation}}
Table~\\ref{{tab:abl_participation}} and Figure~\\ref{{fig:abl_participation}} report the node participation and penalty enforcement outcomes across the 30 measured epochs:
\\begin{{enumerate}}
\\item \\textbf{{Malicious participation share}}: the proportion of malicious node-epochs receiving ALLOW or WARN actions rather than penalties. The denominator is the total number of malicious node-epochs across the 30 measured epochs (10 malicious nodes $\\times$ 30 epochs = 300 node-epochs per seed; 1,500 across all 5 seeds). Before sleeper activation (activation epochs drawn from $\\{{3, 4, 5\\}}$), sleeper agents behave honestly and receive ALLOW actions; dormant sleeper node-epochs count 6 in seed 42, 3 in seeds 43 and 44, and 0 in seeds 45 and 46 (average 2.40 per seed). Across all 30 epochs, malicious participation share under A0 is 2.80\\% $\\pm$ 0.84\\%. If restricted to post-activation epochs, the malicious participation share is 2.02\\% $\\pm$ 0.02\\%. For A4, A5, and A8, the malicious participation share is 100\\% by construction: with ML scoring or mitigation disabled the harness assigns ALLOW to every node, so this result follows from the definition and is not an empirical finding. Paired $t$ and $p$ values are not reported for these rows.
\\item \\textbf{{Honest penalty rate}}: 0.00\\% across all configurations and seeds (honest\\_penalty\\_rate was 0\\% in all configurations).
\\item \\textbf{{Time to first quarantine}}: Time-to-first-quarantine is determined by the EWMA update rule ($\\alpha = 0.3$) and the penalty threshold ($R < 0.38$), so zero variance is expected and is not an empirical finding. Without exponential smoothing (A6, $\\alpha = 1.0$), sleeper agents were penalised 2 epochs earlier in this harness, honest\\_penalty\\_rate was 0\\% in all configurations, and therefore the harness cannot measure the stability benefit that EWMA is designed to provide.
\\end{{enumerate}}

\\begin{{table}}[htbp]
\\centering
\\footnotesize
\\caption{{Node Participation and Penalty Enforcement Results (Series P1: 5 Seeds, 30 Measured Epochs)}}
\\label{{tab:abl_participation}}
\\begin{{tabular}}{{llcccp{{6cm}}}}
\\toprule
\\textbf{{Config}} & \\textbf{{Description}} & \\textbf{{Mal. Participation (\\%)}} & \\textbf{{Honest Penalty}} & \\textbf{{TTFQ (epochs)}} & \\textbf{{Classification}} \\\\
\\midrule
\\textbf{{A0}} & Full system & {mit_df.loc['A0']['mal_participation_mean']:.2f} $\\pm$ {mit_df.loc['A0']['mal_participation_sd']:.2f} & 0.00\\% & 2.0 $\\pm$ 0.0 & Reference Baseline \\\\
\\textbf{{A1}} & Single shard & {mit_df.loc['A1']['mal_participation_mean']:.2f} $\\pm$ {mit_df.loc['A1']['mal_participation_sd']:.2f} & 0.00\\% & 2.0 $\\pm$ 0.0 & Identical to full system \\\\
\\textbf{{A2}} & Random shard assign & {mit_df.loc['A2']['mal_participation_mean']:.2f} $\\pm$ {mit_df.loc['A2']['mal_participation_sd']:.2f} & 0.00\\% & 2.0 $\\pm$ 0.0 & Identical to full system \\\\
\\textbf{{A3}} & Random leader & {mit_df.loc['A3']['mal_participation_mean']:.2f} $\\pm$ {mit_df.loc['A3']['mal_participation_sd']:.2f} & 0.00\\% & 2.0 $\\pm$ 0.0 & Identical to full system \\\\
\\textbf{{A4}} & No ML scoring & {mit_df.loc['A4']['mal_participation_mean']:.2f} $\\pm$ {mit_df.loc['A4']['mal_participation_sd']:.2f} & 0.00\\% & Censored & 100\\% by construction (ALLOW assigned) \\\\
\\textbf{{A5}} & No mitigation & {mit_df.loc['A5']['mal_participation_mean']:.2f} $\\pm$ {mit_df.loc['A5']['mal_participation_sd']:.2f} & 0.00\\% & Censored & 100\\% by construction (ALLOW assigned) \\\\
\\textbf{{A6}} & Raw scoring & {mit_df.loc['A6']['mal_participation_mean']:.2f} $\\pm$ {mit_df.loc['A6']['mal_participation_sd']:.2f} & 0.00\\% & 0.0 $\\pm$ 0.0 & Consistent difference of -2.00 pp \\\\
\\textbf{{A8}} & Single shard, unmit. & {mit_df.loc['A8']['mal_participation_mean']:.2f} $\\pm$ {mit_df.loc['A8']['mal_participation_sd']:.2f} & 0.00\\% & Censored & 100\\% by construction (ALLOW assigned) \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}

\\subsubsection{{Detection-Layer Ablation Results}}
To assess the contribution of the individual machine learning classifiers within the ensemble pipeline, an offline detection ablation was executed under Stratified 5-Fold Cross-Validation on both the primary prototype dataset and a challenging secondary benchmark with adversarial noise and boundary overlap. The full methodology, performance metrics, and paired fold-difference analyses are detailed in Appendix~\\ref{{sec:app_detection_ablation}}, with summary comparisons shown in Figure~\\ref{{fig:abl_detection}}. Under cross-validation, the stacked ensemble achieves high detection performance on synthetic telemetry but does not exhibit a statistically significant improvement over Random Forest alone (primary paired F1 difference: +0.024 pp, 95\\% CI [-0.043 pp, +0.091 pp], $p = 0.37390$; hard benchmark paired F1 difference: +0.072 pp, 95\\% CI [-0.333 pp, +0.477 pp], $p = 0.64781$).

\\subsubsection{{Measured Computational Overhead}}
Table~\\ref{{tab:abl_overhead}} reports the measured in-process wall-clock overhead across components evaluated in this harness, timed using \\texttt{{time.perf\\_counter()}} around the real Python function executions. Values are reported to 4 significant digits with 95\\% confidence intervals. The total measured in-process compute time across all five subroutines averages {total_compute_ms:.4g} ms per epoch across the 50-node network. The ``Share of Measured Compute'' represents the exact component execution time divided by the total measured compute ({total_compute_ms:.4g} ms).

\\begin{{table}}[htbp]
\\centering
\\small
\\caption{{Measured Wall-Clock Overhead of Security Components}}
\\label{{tab:abl_overhead}}
\\begin{{tabular}}{{lcccc}}
\\toprule
\\textbf{{Component}} & \\textbf{{Mean Time (ms)}} & \\textbf{{95\\% CI (ms)}} & \\textbf{{Unit}} & \\textbf{{Share of Compute (\\%)}} \\\\
\\midrule
ML Scoring & {t_ml:.4g} & [{time_df.loc['ML Scoring', 'time_ci95_lo']:.4g}, {time_df.loc['ML Scoring', 'time_ci95_hi']:.4g}] & per epoch, whole network & {pct_ml:.4g} \\% \\\\
Shard Assignment & {t_assign:.4g} & [{time_df.loc['Shard Assignment', 'time_ci95_lo']:.4g}, {time_df.loc['Shard Assignment', 'time_ci95_hi']:.4g}] & per epoch, whole network & {pct_assign:.4g} \\% \\\\
Leader Election & {t_ldr:.4g} & [{time_df.loc['Leader Election', 'time_ci95_lo']:.4g}, {time_df.loc['Leader Election', 'time_ci95_hi']:.4g}] & per epoch, whole network & {pct_ldr:.4g} \\% \\\\
Mitigation Evaluation & {t_mit:.4g} & [{time_df.loc['Mitigation Evaluation', 'time_ci95_lo']:.4g}, {time_df.loc['Mitigation Evaluation', 'time_ci95_hi']:.4g}] & per epoch, whole network & {pct_mit:.4g} \\% \\\\
EWMA Smoothing & {t_ewma:.4g} & [{time_df.loc['EWMA Smoothing', 'time_ci95_lo']:.4g}, {time_df.loc['EWMA Smoothing', 'time_ci95_hi']:.4g}] & per epoch, whole network & {pct_ewma:.4g} \\% \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}

{overhead_reconciliation_sentence}

\\subsubsection{{Observational Analysis of Canonical Table 5.9}}
Table~\\ref{{tab:abl_canonical_decomp}} provides an observational, non-causal decomposition of headline Table 5.9, reporting proposed throughput per shard, the ratio of proposed throughput to Proof-of-Work, and consensus latency reduction relative to PoW across all 20 network scales evaluated in the canonical benchmark.

\\begin{{table}}[htbp]
\\centering
\\footnotesize
\\caption{{Observational Decomposition of Canonical Table 5.9}}
\\label{{tab:abl_canonical_decomp}}
\\begin{{tabular}}{{ccccccc}}
\\toprule
\\textbf{{Nodes}} & \\textbf{{Shards}} & \\textbf{{Proposed TPS}} & \\textbf{{PoW TPS}} & \\textbf{{Proposed TPS / Shard}} & \\textbf{{Proposed / PoW Ratio}} & \\textbf{{Latency reduction (fraction)}} \\\\
\\midrule
{decomp_table_tex}
\\bottomrule
\\end{{tabular}}
\\end{{table}}

{caveat_paragraph_5_9}

\\subsubsection{{Dynamic Difficulty Adjustment and Adaptive Mechanisms}}
{template_d_not_found}

\\subsubsection{{Interpretation and Limitations}}
Under the controlled ablation configuration (Table~\\ref{{tab:abl_design}}), the architectural component whose removal produced the largest increase in the attack success proxy was reputation-weighted leader election (A3: +71.33 percentage points, closely matching the theoretical random expectation of 73.79\\% for 6 shards). In the detection layer, Random Forest and the stacked ensemble achieved statistically indistinguishable performance under cross-validation (F1 paired difference 95\\% CI [-0.043 pp, +0.091 pp]), with the stacked ensemble exhibiting no statistically significant advantage over Random Forest alone. These results describe component-level effects within the tested simulated network ($N = 50$ nodes, 5 random seeds, 30 measured epochs) with synthetic adversary models; they should not be extrapolated to live multi-node testbeds, wild network traffic, or arbitrary adversary models without further empirical validation.
"""

    with open(os.path.join(TEXT_DIR, "ch5_5.5.12_ablation.md"), "w", encoding="utf-8") as f:
        f.write(md_8_3)
    with open(os.path.join(TEXT_DIR, "ch5_5.5.12_ablation.tex"), "w", encoding="utf-8") as f:
        f.write(tex_8_3)

    # -------------------------------------------------------------------------
    # Appendix: Detection Layer Ablation (Item 6)
    # -------------------------------------------------------------------------
    appendix_mandatory_text = (
        "These experiments were run on the 13 behavioural features of the implemented prototype "
        "(accuracy, false_positive_rate, false_negative_rate, avg_rt_error, max_rt_error, peer_agreement_rate, "
        "historical_accuracy, accuracy_std_dev, report_consistency, sudden_change_score, ssl_accuracy, uptime_deviation, "
        "rt_consistency), generated synthetically. They differ from the eight RIPE-derived features of Section 5.2.1.4 "
        "used for Table 5.8; the results therefore describe the relative behaviour of the model variants on the prototype's "
        "feature set and are not a re-evaluation of the reported pipeline."
    )

    recomputed_disclaimer = (
        "These values were recomputed in this study on the dataset described above, with a fixed seed and cross-validation; "
        "Table 5.8 remains the reported result of the integrated pipeline and the values are not directly comparable."
    )

    paired_test_note = "Folds share training data, so these paired tests are approximate and are reported as descriptive; n = 5 folds."

    app_md = f"""# Appendix: Detection-Layer Component Ablation

### 1. Prototype Feature Set and Experimental Setup
{appendix_mandatory_text}

{recomputed_disclaimer}

### [Table app_det_primary]: Detection Layer 5-Fold Cross-Validation Performance on Primary Dataset (Mean ± SD)
| Detector Model | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | ROC-AUC |
|---|:---:|:---:|:---:|:---:|:---:|
| Isolation Forest (IF alone) | 98.66 ± 0.28 | 97.28 ± 1.25 | 97.40 ± 1.42 | 97.33 ± 0.56 | 0.9989 ± 0.0004 |
| Random Forest (RF alone) | 99.91 ± 0.10 | 100.00 ± 0.00 | 99.65 ± 0.42 | 99.82 ± 0.21 | 1.0000 ± 0.0000 |
| RF + IF (Simple Average) | 99.88 ± 0.13 | 100.00 ± 0.00 | 99.50 ± 0.50 | 99.75 ± 0.25 | 0.9999 ± 0.0001 |
| Stacked Ensemble (Full) | 99.93 ± 0.08 | 100.00 ± 0.00 | 99.70 ± 0.33 | 99.85 ± 0.16 | 0.9982 ± 0.0033 |

### [Table app_det_primary_diff]: Paired Per-Fold Differences vs Stacked Ensemble on Primary Dataset (Stacked Minus Model)
| Comparison | F1 Difference (pp) [Mean ± SD] | 95% CI of Difference | Paired $t$ | $p$-value | ROC-AUC Difference [Mean ± SD] | 95% CI of Difference | Paired $t$ | $p$-value |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Stacked minus RF alone | +0.024 ± 0.054 | [-0.043, +0.091] | 1.000 | 0.37390 | -0.0017 ± 0.0033 | [-0.0058, +0.0023] | -1.193 | 0.29883 |
| Stacked minus IF alone | +2.522 ± 0.502 | [+1.899, +3.145] | 11.236 | 0.00036 | -0.0007 ± 0.0032 | [-0.0047, +0.0033] | -0.458 | 0.67065 |
| Stacked minus RF+IF Average | +0.102 ± 0.105 | [-0.029, +0.233] | 2.168 | 0.09605 | -0.0017 ± 0.0033 | [-0.0058, +0.0024] | -1.162 | 0.30981 |

{paired_test_note}

Because the 95% confidence interval for the paired F1 difference between Stacked Ensemble and Random Forest spans zero ([-0.043 pp, +0.091 pp], paired $t = 1.000, p = 0.37390$), the stacked ensemble does not achieve a statistically significant performance gain over Random Forest alone on this dataset.

### [Table app_det_hard]: Detection Layer 5-Fold Cross-Validation Performance on Hard Dataset (4,500 Samples, Mean ± SD)
| Detector Model | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | ROC-AUC |
|---|:---:|:---:|:---:|:---:|:---:|
| Isolation Forest (IF alone) | 84.89 ± 0.48 | 99.53 ± 0.49 | 54.93 ± 1.65 | 70.78 ± 1.28 | 0.9810 ± 0.0037 |
| Random Forest (RF alone) | 99.18 ± 0.29 | 99.39 ± 0.55 | 98.13 ± 0.90 | 98.76 ± 0.44 | 0.9997 ± 0.0009 |
| RF + IF (Simple Average) | 99.00 ± 0.35 | 99.86 ± 0.19 | 97.13 ± 1.10 | 98.48 ± 0.55 | 0.9996 ± 0.0011 |
| Stacked Ensemble (Full) | 99.22 ± 0.22 | 99.20 ± 0.88 | 98.47 ± 0.80 | 98.83 ± 0.33 | 0.9982 ± 0.0022 |

### [Table app_det_hard_diff]: Paired Per-Fold Differences vs Stacked Ensemble on Hard Dataset (Stacked Minus Model)
| Comparison | F1 Difference (pp) [Mean ± SD] | 95% CI of Difference | Paired $t$ | $p$-value | ROC-AUC Difference [Mean ± SD] | 95% CI of Difference | Paired $t$ | $p$-value |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Stacked minus RF alone | +0.072 ± 0.327 | [-0.333, +0.477] | 0.493 | 0.64781 | -0.0015 ± 0.0020 | [-0.0040, +0.0010] | -1.716 | 0.16135 |
| Stacked minus IF alone | +28.052 ± 1.484 | [+26.210, +29.894] | 42.280 | 0.00000 | +0.0164 ± 0.0036 | [+0.0119, +0.0208] | 10.241 | 0.00051 |
| Stacked minus RF+IF Average | +0.354 ± 0.571 | [-0.355, +1.063] | 1.387 | 0.23771 | -0.0012 ± 0.0018 | [-0.0034, +0.0010] | -1.512 | 0.20511 |

{paired_test_note}

On the hard dataset, the paired F1 confidence interval between Stacked Ensemble and Random Forest similarly spans zero ([-0.333 pp, +0.477 pp], paired $t = 0.493, p = 0.64781$), confirming that the stacked ensemble does not rank significantly above Random Forest alone under boundary overlap and adversarial jitter.
"""

    app_tex = f"""\\section{{Detection-Layer Component Ablation}}
\\label{{sec:app_detection_ablation}}

\\subsection{{Prototype Feature Set and Experimental Setup}}
{appendix_mandatory_text}

{recomputed_disclaimer}

\\begin{{table}}[htbp]
\\centering
\\small
\\caption{{Detection Layer 5-Fold Cross-Validation Performance on Primary Dataset (Mean $\\pm$ SD)}}
\\label{{tab:app_det_primary}}
\\begin{{tabular}}{{lccccc}}
\\toprule
\\textbf{{Detector Model}} & \\textbf{{Accuracy (\\%)}} & \\textbf{{Precision (\\%)}} & \\textbf{{Recall (\\%)}} & \\textbf{{F1-Score (\\%)}} & \\textbf{{ROC-AUC}} \\\\
\\midrule
Isolation Forest (IF alone) & 98.66 $\\pm$ 0.28 & 97.28 $\\pm$ 1.25 & 97.40 $\\pm$ 1.42 & 97.33 $\\pm$ 0.56 & 0.9989 $\\pm$ 0.0004 \\\\
Random Forest (RF alone) & 99.91 $\\pm$ 0.10 & 100.00 $\\pm$ 0.00 & 99.65 $\\pm$ 0.42 & 99.82 $\\pm$ 0.21 & 1.0000 $\\pm$ 0.0000 \\\\
RF + IF (Simple Average) & 99.88 $\\pm$ 0.13 & 100.00 $\\pm$ 0.00 & 99.50 $\\pm$ 0.50 & 99.75 $\\pm$ 0.25 & 0.9999 $\\pm$ 0.0001 \\\\
Stacked Ensemble (Full) & 99.93 $\\pm$ 0.08 & 100.00 $\\pm$ 0.00 & 99.70 $\\pm$ 0.33 & 99.85 $\\pm$ 0.16 & 0.9982 $\\pm$ 0.0033 \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}

\\begin{{table}}[htbp]
\\centering
\\footnotesize
\\caption{{Paired Per-Fold Differences vs Stacked Ensemble on Primary Dataset (Stacked Minus Model)}}
\\label{{tab:app_det_primary_diff}}
\\begin{{tabular}}{{lcccc}}
\\toprule
\\textbf{{Comparison}} & \\textbf{{F1 Diff (pp) [95\\% CI]}} & \\textbf{{F1 $p$-value}} & \\textbf{{ROC-AUC Diff [95\\% CI]}} & \\textbf{{AUC $p$-value}} \\\\
\\midrule
Stacked minus RF alone & +0.024 [-0.043, +0.091] & 0.37390 & -0.0017 [-0.0058, +0.0023] & 0.29883 \\\\
Stacked minus IF alone & +2.522 [+1.899, +3.145] & 0.00036 & -0.0007 [-0.0047, +0.0033] & 0.67065 \\\\
Stacked minus RF+IF Average & +0.102 [-0.029, +0.233] & 0.09605 & -0.0017 [-0.0058, +0.0024] & 0.30981 \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}

\\noindent\\textit{{{paired_test_note}}}

Because the 95\\% confidence interval for the paired F1 difference between Stacked Ensemble and Random Forest spans zero ([-0.043 pp, +0.091 pp], paired $t = 1.000, p = 0.37390$), the stacked ensemble does not achieve a statistically significant performance gain over Random Forest alone on this dataset.

\\begin{{table}}[htbp]
\\centering
\\small
\\caption{{Detection Layer 5-Fold Cross-Validation Performance on Hard Dataset (4,500 Samples, Mean $\\pm$ SD)}}
\\label{{tab:app_det_hard}}
\\begin{{tabular}}{{lccccc}}
\\toprule
\\textbf{{Detector Model}} & \\textbf{{Accuracy (\\%)}} & \\textbf{{Precision (\\%)}} & \\textbf{{Recall (\\%)}} & \\textbf{{F1-Score (\\%)}} & \\textbf{{ROC-AUC}} \\\\
\\midrule
Isolation Forest (IF alone) & 84.89 $\\pm$ 0.48 & 99.53 $\\pm$ 0.49 & 54.93 $\\pm$ 1.65 & 70.78 $\\pm$ 1.28 & 0.9810 $\\pm$ 0.0037 \\\\
Random Forest (RF alone) & 99.18 $\\pm$ 0.29 & 99.39 $\\pm$ 0.55 & 98.13 $\\pm$ 0.90 & 98.76 $\\pm$ 0.44 & 0.9997 $\\pm$ 0.0009 \\\\
RF + IF (Simple Average) & 99.00 $\\pm$ 0.35 & 99.86 $\\pm$ 0.19 & 97.13 $\\pm$ 1.10 & 98.48 $\\pm$ 0.55 & 0.9996 $\\pm$ 0.0011 \\\\
Stacked Ensemble (Full) & 99.22 $\\pm$ 0.22 & 99.20 $\\pm$ 0.88 & 98.47 $\\pm$ 0.80 & 98.83 $\\pm$ 0.33 & 0.9982 $\\pm$ 0.0022 \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}

\\begin{{table}}[htbp]
\\centering
\\footnotesize
\\caption{{Paired Per-Fold Differences vs Stacked Ensemble on Hard Dataset (Stacked Minus Model)}}
\\label{{tab:app_det_hard_diff}}
\\begin{{tabular}}{{lcccc}}
\\toprule
\\textbf{{Comparison}} & \\textbf{{F1 Diff (pp) [95\\% CI]}} & \\textbf{{F1 $p$-value}} & \\textbf{{ROC-AUC Diff [95\\% CI]}} & \\textbf{{AUC $p$-value}} \\\\
\\midrule
Stacked minus RF alone & +0.072 [-0.333, +0.477] & 0.64781 & -0.0015 [-0.0040, +0.0010] & 0.16135 \\\\
Stacked minus IF alone & +28.052 [+26.210, +29.894] & 0.00000 & +0.0164 [+0.0119, +0.0208] & 0.00051 \\\\
Stacked minus RF+IF Average & +0.354 [-0.355, +1.063] & 0.23771 & -0.0012 [-0.0034, +0.0010] & 0.20511 \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}

\\noindent\\textit{{{paired_test_note}}}

On the hard dataset, the paired F1 confidence interval between Stacked Ensemble and Random Forest similarly spans zero ([-0.333 pp, +0.477 pp], paired $t = 0.493, p = 0.64781$), confirming that the stacked ensemble does not rank significantly above Random Forest alone under boundary overlap and adversarial jitter.
"""

    with open(os.path.join(TEXT_DIR, "appendix_detection_ablation.md"), "w", encoding="utf-8") as f:
        f.write(app_md)
    with open(os.path.join(TEXT_DIR, "appendix_detection_ablation.tex"), "w", encoding="utf-8") as f:
        f.write(app_tex)

    print("All Markdown and LaTeX files rendered successfully.")

if __name__ == "__main__":
    render_all()
